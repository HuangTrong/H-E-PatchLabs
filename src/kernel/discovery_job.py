"""# MỚI (P15): discovery is a single cohort-level job, separate from slides."""
from __future__ import annotations
import argparse
import importlib
import sys
from src.kernel.job_selector import JobRegistry, SelectorError, selected_job


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--job-registry', required=True)
    parser.add_argument('--job-key', required=True)
    args = parser.parse_args()
    registry = JobRegistry(args.job_registry)
    try:
        args.job_record = registry.get(args.job_key)
    finally:
        registry.close()
    record = args.job_record
    if record['stage'] != '01' or record['source'] != record['params']['raw_dir']:
        raise SelectorError('Discovery selector mismatch')
    argv = ['01_build_manifest.py']
    for key, value in record['params'].items():
        if key not in {'raw_dir', 'output', 'clinical', 'registry', 'cohort', 'overwrite', 'recursive'}:
            raise SelectorError('Unknown discovery parameter')
        if value is not None and value is not False:
            argv.append('--'+key.replace('_', '-'))
            if value is not True:
                argv.append(str(value))
    with selected_job(args):
        sys.argv = argv
        importlib.import_module('scripts.01_build_manifest').main()


if __name__ == '__main__':
    main()
