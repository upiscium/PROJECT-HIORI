"""python -m hiori.backup create|verify|restore|after-start   (docs/r24-backup.md; the copy is NOT encrypted yet)"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from hiori.backup import bundle
from hiori.backup.manifest import BackupRefused, Manifest

_UNITS = [name for name in bundle.OUTSIDE if name.startswith("units/")]


def _show(manifest: Manifest) -> None:
    """Numbers and names only.  An old copy that is complete passes, so a person must look at the first two lines."""

    counts = manifest.counts
    print(f"写した日時: {manifest.copied_at}")
    print(f"最後の番号: {counts.journal_last_sequence}(Journal)、{counts.agent_state_last_sequence}(状態)")
    print(f"件数: 経験 {counts.experiences}、semantic {counts.semantic}、chroma " + "、".join(f"{k} {v}" for k, v in counts.chroma.items()))
    for path, tables in counts.sqlite.items():
        print(f"  {path}: " + "、".join(f"{k} {v}" for k, v in tables.items() if v))
    print(f"ファイル: {len(manifest.files)} 個、{sum(e.size for e in manifest.files):,} バイト")
    print(f"コード: {manifest.code_commit}" + ("(手の変更あり)" if manifest.code_modified else ""))
    for model in manifest.models:
        print(f"モデル: {model.name} {model.sha256}" + ("(記録の値。今回は計算していない)" if model.source == "recorded" else ""))
    if counts.journal_archive_alerts:
        print(f"注意: Journal の保管ファイルに警告が {counts.journal_archive_alerts} 件あります(写す前からのもの)")
    for name in manifest.set_aside:
        print(f"注意: {name} はこの写しに入っていません。別に控えてください")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hiori.backup")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="止まっている灯織を写し、目録を付ける")
    create.add_argument("--root", type=Path, required=True, help=".suzka があるディレクトリ")
    create.add_argument("--config", type=Path, required=True)
    create.add_argument("--discord-config", type=Path, required=True)
    create.add_argument("--discord-state", type=Path, required=True)
    create.add_argument("--unit", type=Path, action="append", required=True, help="3 回: " + "、".join(Path(u).name for u in _UNITS))
    create.add_argument("--code", type=Path, help="git の作業ツリー(省くと --root)")
    create.add_argument("--model-file", type=Path, action="append", default=[], help="ハッシュを計算する")
    create.add_argument("--model-sums", type=Path, action="append", default=[], help="SHA256SUMS の値を使う")
    create.add_argument("target", type=Path)
    for name, text in (("verify", "起動の前に照合する"), ("after-start", "起動して止めた後に、変わったものを見る")):
        commands.add_parser(name, help=text).add_argument("directory", type=Path)
    restore = commands.add_parser("restore", help="空の場所に戻し、照合が通ったときだけ置く")
    restore.add_argument("bundle", type=Path)
    restore.add_argument("target", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            units = {f"units/{path.name}": path for path in args.unit}
            if len(units) != len(args.unit):
                raise BackupRefused("OUTSIDE_FILES", "the same unit twice")
            outside = {bundle.CONFIG: args.config, "discord/discord_bridge.yaml": args.discord_config, "discord/discord_bridge_state.json": args.discord_state, **units}
            models = [bundle.model_file(path) for path in args.model_file] + [entry for path in args.model_sums for entry in bundle.model_sums(path)]
            manifest = bundle.create(args.root, outside, args.target, commit=bundle.code_version(args.code or args.root), models=models)
            print("写しました。まだ暗号化されていません(会話がそのまま読めます)")
        elif args.command == "restore":
            manifest = bundle.restore(args.bundle, args.target)
            print("照合が通り、戻しました")
        elif args.command == "verify":
            manifest = bundle.verify(args.directory)
            print("照合が通りました")
        else:
            result = bundle.after_start(args.directory)
            for label, names in (("無くなった", result.files.missing), ("増えた", result.files.extra), ("変わった", result.files.changed)):
                print(f"{label}ファイル: {len(names)}")
                for name in names:
                    print(f"  {name}")
            for line in result.counts + result.open_work:
                print(f"違い: {line}")
            print("件数と最後の番号は写しと同じです" if not result.counts and not result.open_work else "件数か最後の番号が写しと違います")
            return 1 if result.counts or result.open_work else 0
    except BackupRefused as refused:
        print(f"拒否しました: {refused}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"できませんでした: {type(error).__name__}: {error.strerror}", file=sys.stderr)
        return 1
    _show(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
