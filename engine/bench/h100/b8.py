"""Run both B8 methods with the upstream blockhead recipe and local weight pins."""
import os
from bench.h100.benchmark import SWITCHES
from jetspec.engines.jetspec_plus_plus.launch import runner


def recipe_for(name, packed):
    artifact = {f'h29-{kind}-8plus4': f'h29_{kind}_b8' for kind in ('dflash', 'dspark')}[name]
    recipe = runner.load_recipe(runner.ROOT, 'blockhead', 'graphed', 'blockhead15-800k-graphed')
    recipe.pop('blockhead_source')
    recipe.update(name=name, display_name=f"Adaptive {name.split('-')[1]} H29 8+4" if packed else 'Stock B8', blockhead_artifact=artifact,
                  blockhead_file_sha256=runner._artifact_files(runner._manifest_artifacts()[artifact]))
    if packed:
        recipe['environment'].update(dict.fromkeys(SWITCHES, '1'))
    return recipe


if __name__ == '__main__':
    args = runner._parser().parse_args()
    args.resolved_recipe = recipe_for(args.recipe, os.environ.get('ICE_PACKED_B8') == '1')
    runner._main(args)
