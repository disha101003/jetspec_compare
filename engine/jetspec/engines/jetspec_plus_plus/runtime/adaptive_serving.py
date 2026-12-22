"""H29 8+4 speculator for JetSpec++'s single-request, single-GPU block-head slot."""
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from safetensors.torch import load_file
from jetspec.engines.jetspec_plus_plus.kernels import fused_decoder as fused
from jetspec.engines.jetspec_plus_plus.kernels.rows.embed_gather import embedding_norm
from jetspec.engines.jetspec_plus_plus.kernels.passes.jpass_len_attention import attend
from jetspec.engines.jetspec_plus_plus.kernels.row_qkv_cache import qkv_norm_rotary_cache
from jetspec.engines.jetspec_plus_plus.models.context import get_context
from jetspec.engines.jetspec_plus_plus.serving.speculate_types import SpeculateResult
from bench.jetspec_plus_plus.baselines.speculator_blockhead import SpeculatorBlockhead


@triton.jit
def _pack_branch_mask(OUT, START, RELATIVE, KEYS: tl.constexpr, CAP: tl.constexpr,
                      BRANCHES: tl.constexpr, BYTES: tl.constexpr, BLOCK: tl.constexpr):
    byte = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    shift = tl.arange(0, 8)
    bit = byte[:, None] * 8 + shift[None, :]
    row, key = bit // KEYS, bit % KEYS
    branch = tl.minimum(row // 7, BRANCHES - 1)
    relative = tl.load(RELATIVE + branch)
    body = key - CAP - 8
    live = ((key < tl.load(START)) | ((key >= CAP) & (key < CAP + relative))
            | ((body >= 0) & (body // 7 == branch)))
    packed = tl.sum(live.to(tl.int32) << shift[None, :], 1)
    tl.store(OUT + byte, packed.to(tl.uint8), byte < BYTES)


def packed_branch_mask(key_positions, capacity, start, relative):
    """Expose confirmed KV, the predicted accepted prefix, and only the query's own block."""
    branches = relative.numel()
    padded_rows = (7 * branches + 15) // 16 * 16
    if relative.is_cuda:
        keys = key_positions.numel()
        size = padded_rows * keys // 8
        out = torch.empty(size, device=relative.device, dtype=torch.uint8)
        _pack_branch_mask[(triton.cdiv(size, 128),)](
            out, start, relative, keys, capacity, branches, size, 128)
        return out
    branch = (key_positions[:padded_rows] // 7).clamp_max(branches - 1)
    key = key_positions[None, :]
    mask = (key < start) | ((key >= capacity) & (key < capacity + relative[branch, None]))
    body_slot = key - (capacity + 8)
    mask |= (body_slot >= 0) & (body_slot // 7 == branch[:, None])
    # The kernel reads one little-endian bitstream, with no byte padding between rows.
    bits = mask.flatten().to(torch.uint8).reshape(-1, 8)
    return (bits << key_positions[:8].to(torch.uint8)).sum(-1).to(torch.uint8)


def proposal_stats(logits, tokens, ranks):
    lp = logits.float().log_softmax(-1)
    prob = lp.exp()
    # Keep native probability topk for ties, including the boundary of the top nine.
    top = prob.topk(9, dim=-1)
    match = top.indices == tokens[:, None]
    drop = torch.where(match.any(-1), match.long().argmax(-1), 8)
    alt = top.indices.gather(1, ranks + (ranks >= drop[:, None]).long())
    conf = torch.stack((lp.gather(1, tokens[:, None]).flatten().clamp_min(-20) / 5,
                        -prob.mul_(lp).sum(-1) / 5, top.values[:, 0] - top.values[:, 1]), 1)
    return alt, conf, lp.gather(1, alt)


def match_branch(packet, offset, anchor):
    for index, (position, token, *proposal) in enumerate(packet):
        if position == offset and token == anchor:
            return index, proposal
    return None, None


@triton.jit
def _select_branch(COUNT, RECOVERY, EPOCH, POS, ANCHORS, TOKENS, OUT):
    # Match the first identical (committed length, recovery) pair, as in match_branch.
    lane = tl.arange(0, 16)
    count = tl.load(COUNT)
    recovery = tl.load(RECOVERY)
    pos = tl.load(POS + lane, lane < 12, other=-1)
    anchor = tl.load(ANCHORS + lane, lane < 12, other=-1)
    index = tl.min(tl.where((pos == count + 1) & (anchor == recovery), lane, 12), 0)
    tl.store(OUT, count)
    tl.store(OUT + 1, recovery)
    tl.store(OUT + 2, tl.load(EPOCH))
    tl.store(OUT + 3, index)
    ids = tl.load(TOKENS + index * 7 + lane, (index < 12) & (lane < 7), other=0)
    tl.store(OUT + 4 + lane, ids, lane < 7)


class AdaptiveBody:
    def __init__(self, directory, target, capacity):
        config = json.loads((directory/'config.json').read_text())
        fit = torch.load(directory/'best.pt', map_location='cpu', weights_only=True)
        if (fit['probe_layer'], fit['missing_layer'], fit['block_size']) != (29,34,8):
            raise ValueError('Requires a fitted Qwen3-8B H29 B8 checkpoint')
        if config['target_layer_ids'] != [1,9,17,25,33] or config['block_size'] != 7 or config.get('sliding_window'):
            raise ValueError('Unexpected DeepSpec checkpoint architecture')
        self.eps = config['rms_norm_eps']
        self.mask_id = config['mask_token_id']
        self.device = target.lm_head.weight.device
        self.target = target
        self.capacity = (capacity+63)//64*64
        self.taps = {}
        self.stream = torch.cuda.Stream(device=self.device)
        # Allocate the speculative scratch after the padded prefix. The J-pass
        # kernel can skip untouched prefix tiles using the live prefix length.
        self.keys = self.capacity+8+7*12
        self.weights = load_file(str(directory/'model.safetensors'), device=str(self.device))
        markov_keys = ('markov_head.markov_w1.weight','markov_head.markov_w2.weight')
        if config.get('markov_rank',0):
            if config.get('markov_head_type') != 'vanilla' or not all(k in self.weights for k in markov_keys):
                raise ValueError('Requires the trained vanilla DSpark Markov head')
        elif any(k in self.weights for k in markov_keys):
            raise ValueError('Unexpected Markov weights for a non-Markov checkpoint')
        self.layers = []
        for i in range(config['num_hidden_layers']):
            prefix = f'layers.{i}.'
            layer = {key[len(prefix):]: self.weights.pop(key) for key in list(self.weights) if key.startswith(prefix)}
            layer['qkv'] = torch.cat([layer.pop('self_attn.'+s+'_proj.weight') for s in 'qkv'])
            layer['kv'] = layer['qkv'][4096:]
            layer['gate_up'] = torch.cat([layer.pop('mlp.gate_proj.weight'),layer.pop('mlp.up_proj.weight')])
            layer['cache'] = torch.zeros((self.keys,2,1,8,128),device=self.device,dtype=torch.bfloat16)
            self.layers.append(layer)
        self.lm_kn = self.weights.pop('lm_head.weight').T.contiguous()
        from .routing_probe import ProbabilityRoutingHead
        repo = Path(__file__).resolve().parents[5]
        pair = '8b-' + directory.name
        data = repo/'checkpoints/probes'/pair
        state = torch.load(data/'H29.pt',map_location='cpu',weights_only=True)
        self.head = ProbabilityRoutingHead(state['head'],4096,7,self.device)
        self.probe = {k:v.to(device=self.device,dtype=torch.bfloat16) for k,v in state['base'].items()}
        self.selector = None
        if directory.name == 'dflash':
            weights = json.loads((data/'selector.json').read_text())
            self.selector = [torch.tensor(weights[k],device=self.device,dtype=torch.float32) for k in ('weights','positions','ranks')]
            shortlist = json.loads((data/'bonus-shortlist.json').read_text())['ids']
        else:
            shortlist = json.loads((repo/'data/configs/bonus_vocabulary.json').read_text())
        self.bonus_ids = torch.tensor(shortlist,dtype=torch.long,device=self.device)
        self.bonus_matrix = target.lm_head.weight.index_select(0,self.bonus_ids)
        bonus = torch.load(repo/'checkpoints/pairs'/pair/'bonus.pt',map_location='cpu',weights_only=True)
        self.bonus_down,self.bonus_up = [bonus[k].to(self.device,torch.bfloat16) for k in ('down.weight','up.weight')]
        # The reference stores BF16 parameters and evaluates calibration in FP32.
        for k in ['probe_bias', 'fuse_w1', 'fuse_w2', 'fuse_b']:
            self.probe[k] = self.probe[k].float()
        self.down,self.up = [fit['adapter'][k].to(device=self.device,dtype=torch.float32) for k in ('0.weight','1.weight')]
        theta = config.get('rope_parameters',{}).get('rope_theta',config.get('rope_theta',1000000.))
        inv = 1 / theta**(torch.arange(0,128,2,device=self.device,dtype=torch.float32)/128)
        angles = torch.outer(torch.arange(self.capacity+128,device=self.device,dtype=torch.float32),inv).repeat(1,2)
        self.cos,self.sin = angles.cos().bfloat16(),angles.sin().bfloat16()
        self.pos = torch.arange(self.keys,device=self.device)
        self.start = torch.zeros(1,device=self.device,dtype=torch.long)
        self.anchor = torch.zeros_like(self.start)
        self.tokens = torch.zeros(7,device=self.device,dtype=torch.long)
        self.logits = torch.zeros((7,self.lm_kn.shape[1]),device=self.device,dtype=torch.bfloat16)
        self.positions = torch.zeros(12,device=self.device,dtype=torch.long)
        self.anchors = torch.zeros_like(self.positions)
        self.candidates = torch.zeros((12,7),device=self.device,dtype=torch.long)
        self.candidate_logits = torch.zeros((12,*self.logits.shape),device=self.device,dtype=torch.bfloat16)
        self.generation = torch.zeros((),device=self.device,dtype=torch.long)
        # The verifier copies this packet into pinned memory with its normal outcome.
        self.outcome = torch.empty(11, device=self.device, dtype=torch.long)
        self.pending = None
        self.previous_length = None
        self.previous_epoch = None
        self.fresh_graph = self.capture_fresh_graph()
        for n in [2,10,18,26,29]:
            target.model.layers[n-1].register_forward_hook(self.hook(n))
        target.model.layers[-1].register_forward_hook(self.join)

    def select_branch(self, count, recovery):
        _select_branch[(1,)](count, recovery, self.generation, self.positions,
                              self.anchors, self.candidates, self.outcome, num_warps=1)
        return self.outcome

    def verifying(self, value):
        x = value[0] if isinstance(value,tuple) else value
        ctx=get_context()
        return not ctx.is_prefill and ctx.max_seqlen_q == 8 and x.shape == (8,4096)

    def hook(self,n):
        def take(module,args,value):
            if not self.verifying(value):
                return
            self.taps[n] = ((value[0].float()+value[1].float()).bfloat16()
                            if isinstance(value,tuple) else value)
            if n == 2:
                self.stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.stream):
                    self.alt, self.conf, self.logp = proposal_stats(self.logits, self.tokens, self.pos[:8])
            elif n == 29:
                self.stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.stream):
                    self.prepare()
        return take

    def join(self,module,args,value):
        if self.verifying(value):
            torch.cuda.current_stream().wait_stream(self.stream)

    def feature(self,packed,early=None):
        h = F.linear(packed,self.weights['fc.weight'])
        if early is not None:
            h = h + F.linear(F.linear(early.float(),self.down),self.up).to(h.dtype)
        return fused.fast_rms_norm(h,self.weights['hidden_norm.weight'],self.eps)

    def extend(self,feature,absolute,offset):
        cos,sin=self.cos[absolute],self.sin[absolute]
        for layer in self.layers:
            k,v = F.linear(feature,layer['kv']).chunk(2,dim=-1)
            cache=layer['cache'][offset:offset+feature.shape[0]]
            fused.jpass_kv_norm_rotary_cache(k,v,layer['self_attn.k_norm.weight'],cos,sin,
                                             cache[:,0,0],cache[:,1,0],self.eps,8,128)

    def draft(self,anchors,relative,output=None):
        n=anchors.numel()
        positions=(self.start+relative[:,None]+self.pos[:7]).reshape(-1)
        ids=torch.cat((anchors[:,None],anchors.new_full((n,6),self.mask_id)),1)
        h,normalized=embedding_norm(ids,self.weights['embed_tokens.weight'],
                                    self.layers[0]['input_layernorm.weight'],self.eps)
        cos,sin=self.cos[positions],self.sin[positions]
        qrows=7*n
        padded_rows = (qrows + 15) // 16 * 16
        packed = packed_branch_mask(self.pos, self.capacity, self.start, relative)
        # Reuse a graph-owned query buffer across layers. Only the tail needs
        # padding. The QKV kernel overwrites all active rows on every pass.
        query = normalized.new_empty((padded_rows, 32, 128))
        query[qrows:].zero_()
        for i,layer in enumerate(self.layers):
            q,k,v=F.linear(normalized,layer['qkv']).split([4096,1024,1024],dim=-1)
            cache=layer['cache']
            qkv_norm_rotary_cache(q, k, v, layer['self_attn.q_norm.weight'],
                                  layer['self_attn.k_norm.weight'], cos, sin, cache,
                                  self.pos, (self.capacity+8, qrows), self.eps, self.eps,
                                  32, 8, 128, output=query[:qrows])
            att=attend(query,cache,packed,self.start,groups=1,prefix=self.capacity,scale=128**-.5)
            update=F.linear(att[:qrows].reshape(qrows,4096),layer['self_attn.o_proj.weight'])
            normed,h=fused.fast_add_rms_norm(update,h,layer['post_attention_layernorm.weight'],self.eps)
            gate,up=F.linear(normed,layer['gate_up']).chunk(2,dim=-1)
            update=F.linear(fused.ulp_silu_mul(gate,up),layer['mlp.down_proj.weight'])
            norm=(self.layers[i+1]['input_layernorm.weight'] if i+1<len(self.layers)
                  else self.weights['norm.weight'])
            normalized,h=fused.fast_add_rms_norm(update,h,norm,self.eps)
        markov = 'markov_head.markov_w1.weight' in self.weights
        if output is not None and not markov:
            torch.mm(normalized, self.lm_kn, out=output.view(n * 7, -1))
            logits = output
        else:
            logits = (normalized @ self.lm_kn).view(n, 7, -1)
        if not markov:
            return logits.argmax(-1),logits
        previous=anchors
        corrected=[]
        tokens=[]
        for t in range(7):
            bias=F.linear(F.embedding(previous,self.weights['markov_head.markov_w1.weight']),
                          self.weights['markov_head.markov_w2.weight'])
            if output is None:
                step = logits[:, t] + bias
            else:
                step = torch.add(logits[:, t], bias, out=output[:, t])
            previous=step.argmax(-1)
            tokens.append(previous)
            if output is None:
                corrected.append(step)
        return torch.stack(tokens, 1), output if output is not None else torch.stack(corrected, 1)

    def prepare(self):
        early=self.taps[29]
        feature=self.feature(torch.cat([self.taps[n] for n in (2,10,18,26,29)],-1),early)
        self.extend(feature,self.start+self.pos[:8],self.capacity)
        alt,conf=self.alt,self.conf
        p=self.probe
        projected=F.linear(F.linear(early[:7],p['probe_down.weight']),p['probe_up.weight'])
        ids=torch.cat((self.tokens[:,None],alt),dim=1)
        scores=(projected[:,None]*F.embedding(ids,self.target.model.embed_tokens.weight)).float().sum(-1)/64+p['probe_bias']
        alt_scores=scores[:,1:]
        margin=scores[:,0]-alt_scores[:,:self.head.margin_count].amax(-1)
        raw=p['fuse_w1']*margin+conf@p['fuse_w2']+p['fuse_b']
        accept,alts=self.head(early[:7],raw,alt_scores,self.logp)
        accept=accept.sigmoid().clamp(1e-6,1-1e-6)
        reach=F.pad(accept.log().cumsum(0)[:-1],(1,0))
        reject=torch.log1p(-accept)
        if self.selector is None:
            mass=(reach+reject)[:,None]+alts.log_softmax(-1)
        else:
            w,pos,rank=self.selector
            base=w[0]*reach+w[1]*reject+pos+conf@w[4:]
            mass=base[:,None]+w[2]*alts.log_softmax(-1)+w[3]*(self.logp-self.logp.amax(-1,keepdim=True))+rank
        chosen=mass.flatten().argsort(descending=True,stable=True)[:8]
        x=early[-1:]
        bonus_h=fused.fast_rms_norm(x+F.linear(F.linear(x,self.bonus_down),self.bonus_up),self.target.model.norm.weight,self.eps)
        bonus=self.bonus_ids[F.linear(bonus_h,self.bonus_matrix).float().topk(4).indices.flatten()]
        self.positions.copy_(torch.cat([chosen//8+1,self.positions.new_full((4,),8)]))
        self.anchors.copy_(torch.cat([alt.flatten()[chosen],bonus]))
        tokens, _ = self.draft(self.anchors, self.positions, self.candidate_logits)
        self.candidates.copy_(tokens)
        self.generation.add_(1)

    @torch.inference_mode()
    def capture_fresh_graph(self):
        def run():
            t,l=self.draft(self.anchor,torch.zeros_like(self.anchor))
            self.tokens.copy_(t[0])
            self.logits.copy_(l[0])
        # Warm kernels and capture before the first measured request. The graph
        # reads the current anchor, prefix length and KV buffers on each replay.
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        return graph

    def next(self,seq,stage_verify=None):
        length=seq.num_tokens
        anchor=int(seq.recovery_token_id)
        first=seq.jetspec_round==0
        old=0 if first else self.previous_length
        if old is None or not 0<=old<length<=self.capacity or (not first and length-old>8):
            raise ValueError('Unexpected committed prefix length')
        ctx=seq.jetspec_taps[old:length].reshape(length-old,5*4096)
        self.extend(self.feature(ctx),self.pos[old:length],old)
        host_tokens=None
        if first:
            self.pending = None
        else:
            if stage_verify is not None:
                stage_verify(seq,True)
            if self.pending is None:
                raise RuntimeError("Missing H29 verifier outcome")
            count, recovery, epoch, index, *proposal = self.pending
            self.pending = None
            if (count + 1, recovery) != (length - old, anchor):
                raise RuntimeError("H29 verifier outcome disagrees with scheduler")
            if epoch != self.previous_epoch+1:
                raise RuntimeError('Expected one captured H29 branch launch for the verified block')
            if index < 12:
                host_tokens = proposal
                self.tokens.copy_(self.candidates[index])
                self.logits.copy_(self.candidate_logits[index])
        self.start.fill_(length)
        self.anchor.fill_(anchor)
        hit=host_tokens is not None
        if not hit:
            self.fresh_graph.replay()
            if first:
                if stage_verify is not None:
                    stage_verify(seq,True)
                epoch,*host_tokens=torch.cat((self.generation.view(1),self.tokens)).tolist()
            else:
                host_tokens=self.tokens.tolist()
        self.previous_length=length
        self.previous_epoch=epoch
        return self.tokens,self.logits,hit,not first,host_tokens


class AdaptiveSpeculator(SpeculatorBlockhead):
    def __init__(self,lookahead,device,*,target,metrics,verify_runner=None,**kwargs):
        if lookahead!=7:
            raise ValueError('H29 speculator requires seven draft tokens')
        self.lookahead,self.device=lookahead,device
        self.runner=verify_runner
        self.body=target._h29_adaptive
        self.metrics=metrics
        self.blockhead=True
        self.max_num_seqs=1
        self._sequence_caches={}

    @torch.inference_mode()
    def speculate(self,seqs,verify_result):
        seq,=seqs
        stage_verify=(self.runner.prepare_jetspec_mixed_device
                      if getattr(self.runner,'_verify_stage_early_enabled',False) else None)
        tokens,logits,hit,launched,host_tokens=self.body.next(seq,stage_verify)
        if getattr(self.runner,'_verify_input_direct_enabled',False):
            proposal=self.runner.jetspec_n1_input_view()[0]
            proposal[:1].copy_(self.body.anchor)
            proposal[1:].copy_(tokens)
        else:
            proposal=torch.cat((self.body.anchor,tokens))
        before=seq.num_completion_tokens
        for token in [int(seq.recovery_token_id),*host_tokens]:
            seq.append_token(token)
        seq.num_draft_cached_tokens+=8
        seq.jetspec_round+=1
        record=dict(seq_id=seq.seq_id,prompt_index=seq.jetspec_prompt_index,round=seq.jetspec_round,
                    completion_before=before,max_new_tokens=seq.max_new_tokens,head_ms=0.,markov_ms=0.,
                    component_timing_enabled=False,h29_launched=launched,branch_hit=hit,correction_budget=8,bonus_budget=4)
        self.metrics['blockhead_round_records'].append(dict(record,step_index=len(self.metrics['target_step_times']),
                                                           verify_index=len(self.metrics['target_verify_times'])))
        return SpeculateResult(proposal[None],logits[None],blockhead_anatomy=[record])
