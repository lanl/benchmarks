# Pavilion configuration

Pavilion 2 configuration for the benchmarks. The layout follows `pav2-lanl`:
this directory is the Pavilion config directory (`PAV_CONFIG_DIR`) and holds
the Pavilion install in `pav_src`.

```
pav/
  activate.sh           - source this to set up your shell
  update_submodules.sh  - pulls down Pavilion (pav_src)
  pavilion.yaml         - main Pavilion config (working_dir, shared_group, ...)
  pav_src/              - Pavilion source (git submodule)
  hosts/ modes/ platforms/ series/ suites/ tests/ collections/ plugins/
  test_src/             - symlinks to the benchmark sources in this repo
  result_tests/         - saved result data used for result parser testing
```

## Usage

1. `./pav/update_submodules.sh`
   (or `git submodule update --init --recursive pav/pav_src`)
2. `source pav/activate.sh`
   This adds Pavilion to your `$PATH`, exports `PAV_CONFIG_DIR`, and enables
   `pav cd`. All paths are relative to the script, so the repo can be moved.
3. `pav run <test>` or `pav series <series>`

Benchmark sources (`branson`, `umt`, `sparta`, ...) are separate submodules of
the top-level repo and are **not** fetched by `update_submodules.sh`; some are
large. Fetch the ones you need, e.g. `git submodule update --init branson`.

## Notes

- `activate.sh` is based on the output of `pav make-activate`, with the
  absolute paths replaced by paths relative to the script.
- `pavilion.yaml` sets `working_dir` to
  `/usr/projects/hpctest/pavilion/mission_working_dir/`. Change it if you are
  not running on the LANL filesystems.
- `utils/pav_config` is a symlink to this directory, for people who look for
  the Pavilion config in its old location.
