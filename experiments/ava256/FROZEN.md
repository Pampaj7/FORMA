> English translation of the original protocol file experiments/ava256/FROZEN.md; original SHA-256 5275e4d5623eb2cd1afee7631190b53f83096efbcd7ed3f317c721525570122c. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Ava-256: freeze of the confirmatory test

- **Document**: `experiments/ava256/PROTOCOL_CONFIRMATORY_candidate.md`, v9, sha256 `8690afbe6c8d7b6530cc928ca9a78a79416e82e0c133b213ce6ed64096a2c7d2`
- **Commit of the document**: `<commit>` (git tag `ava256-frozen`)
- **Frozen code**: commit `<commit>` (`<commit>`); sha256 of the files in Sec. 11.1
- **Frozen on**: 2026-10-13 17:11:14 UTC

## Execution (Sec. 7, Execution; Sec. 11.9)

Only from a worktree at the commit of the frozen code, with the commit in the environment of every job:

```bash
cd ~/FORMA
experiments/ava256/conf_worktree.sh <commit> ~/wt_ava256_frozen
cd ~/wt_ava256_frozen
export CONF_FROZEN_COMMIT=<commit>
export CONF_SPEC=experiments/ava256/spec/ava256.json
CONF_STEPS="<steps>" sbatch --chdir="$PWD" [node and GPU constraints of Sec. 7] experiments/ava256/conf.sbatch
```

(Translator's note: the code block is left verbatim; `<steps>` stands for the steps to run, and the bracketed text for the node and GPU constraints listed below.)

Constraints: detector and render of the protocols on `<host>`; fit B on `<host>`; ArcFace on `<host>`;
head of R6 on `<host>`; embedding on A100 (`-p <partition> --qos=<qos> --gres=gpu:a100:1`);
varifold and ULRSSM on L40S (`--gres=gpu:l40s:1`). The first step of every job is `conf_common.py verify` (Sec. 11).
