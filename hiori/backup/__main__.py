"""python -m hiori.backup create|inspect|check|restore|verify|after-start   (docs/r24-backup.md)"""

from __future__ import annotations

import argparse
from getpass import getpass
from pathlib import Path
import signal
import sys
import time

from hiori.backup import bundle, private, sealed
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
    print(f"秘密の束の中身: {sealed.secrets_inside(manifest)}")
    print(f"コード: {manifest.code_commit}" + ("(手の変更あり)" if manifest.code_modified else ""))
    for model in manifest.models:
        print(f"モデル: {model.name} {model.sha256}" + ("(記録の値。今回は計算していない)" if model.source == "recorded" else ""))
    if counts.journal_archive_alerts:
        print(f"注意: Journal の保管ファイルに警告が {counts.journal_archive_alerts} 件あります(写す前からのもの)")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m hiori.backup")
    parser.add_argument("--age", type=Path, help="age のプログラム(省くと PATH から)")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="止まっている灯織を写し、暗号化した 2 つの束にする")
    create.add_argument("--root", type=Path, required=True, help=".suzka があるディレクトリ")
    create.add_argument("--config", type=Path, required=True)
    create.add_argument("--discord-config", type=Path, required=True)
    create.add_argument("--discord-state", type=Path, required=True)
    create.add_argument("--unit", type=Path, action="append", required=True, help="3 回: " + "、".join(Path(u).name for u in _UNITS))
    create.add_argument("--code", type=Path, help="git の作業ツリー(省くと --root)")
    create.add_argument("--model-file", type=Path, action="append", default=[], help="ハッシュを計算する")
    create.add_argument("--model-sums", type=Path, action="append", default=[], help="SHA256SUMS の値を使う")
    create.add_argument("--memory-key", type=Path, required=True, help="記憶の束の公開鍵のファイル")
    create.add_argument("--secret-key", type=Path, required=True, help="秘密の束の公開鍵のファイル(別の鍵)")
    create.add_argument("target", type=Path)
    for name, text in (
        ("inspect", "鍵なしで、束が作った時のままかを見る"),
        ("check", "復号して照合する(どこにも置かない)"),
        ("verify", "戻した場所を、最初の起動の前にもう一度照合する"),
        ("after-start", "起動して止めた後に、変わったものを見る"),
    ):
        commands.add_parser(name, help=text).add_argument("directory", type=Path)
    restore = commands.add_parser("restore", help="復号して照合し、通ったときだけ空の場所に置く")
    restore.add_argument("directory", type=Path)
    restore.add_argument("target", type=Path)
    return parser


def _keys() -> bytes:
    if sys.stdin.isatty():
        return sealed.read_keys(getpass("記憶の束の鍵(表示されません): ") + "\n" + getpass("秘密の束の鍵(表示されません): "))
    return sealed.read_keys(sys.stdin.read(65536))


class _Steps:
    def __init__(self) -> None:
        self._last, self._said = time.monotonic(), list[str]()

    def done(self, name: str) -> None:
        now = time.monotonic()
        self._said.append(f"{name} {now - self._last:.2f} 秒")
        self._last = now

    def show(self) -> None:
        print("時間: " + "、".join(self._said))


def _create(args: argparse.Namespace, work: Path) -> None:
    units = {f"units/{path.name}": path for path in args.unit}
    if len(units) != len(args.unit):
        raise BackupRefused("OUTSIDE_FILES", "the same unit twice")
    outside = {bundle.CONFIG: args.config, "discord/discord_bridge.yaml": args.discord_config, "discord/discord_bridge_state.json": args.discord_state, **units}
    age, memory_keys, secret_keys = sealed.find_age(args.age), sealed.recipients(args.memory_key), sealed.recipients(args.secret_key)
    sealed.separate(memory_keys, secret_keys)  # before the API has to be down
    commit, steps = bundle.code_version(args.code or args.root), _Steps()
    models = [bundle.model_file(path) for path in args.model_file] + [entry for path in args.model_sums for entry in bundle.model_sums(path)]
    steps.done("モデルのハッシュ")
    copied = bundle.snapshot(args.root, outside, work, commit=commit, models=models)
    steps.done("写しと目録")
    index = sealed.seal(copied, args.target, age=age, memory_keys=memory_keys, secret_keys=secret_keys)
    steps.done("暗号化")
    print("写して暗号化しました。この機械では復号できないので、中身の照合は鍵のある機械で check か restore をしてください")
    print(sealed.describe(index))
    steps.show()
    print(f"API を止めておく必要があったのは、このうち {copied.stopped_seconds:.2f} 秒")


def _run(args: argparse.Namespace, work: Path) -> int:
    if args.command == "create":
        _create(args, work)
    elif args.command in ("check", "restore"):
        if args.command == "restore":
            bundle.refuse_leftovers(args.target)
        age, keys, steps = sealed.find_age(args.age), _keys(), _Steps()
        tree, manifest = sealed.unseal(args.directory, work, age=age, keys=keys)
        steps.done("復号と照合")
        if args.command == "restore":
            bundle.place(tree, args.target)
            steps.done("置く")
        print("照合が通りました" + ("。戻しました(ここからは暗号化されていません)" if args.command == "restore" else ""))
        _show(manifest)
        steps.show()
    elif args.command == "verify":
        manifest = bundle.verify(args.directory, work)
        print("照合が通りました")
        _show(manifest)
    else:
        result = bundle.after_start(args.directory, work)
        for label, names in (("無くなった", result.files.missing), ("増えた", result.files.extra), ("変わった", result.files.changed)):
            print(f"{label}ファイル: {len(names)}")
            for name in names:
                print(f"  {name}")
        for line in result.changed:
            print(f"進んだもの: {line}")
        for line in result.lost:
            print(f"失われたもの: {line}")
        for line in result.open_work:
            print(f"終わっていない処理: {line}")
        if result.lost or result.open_work:
            print("写しのとおりではありません")
            return 1
        print("写しのものは全部あります。" + ("起動後に進んだものは上のとおりです" if result.changed else "件数と最後の番号は写しと同じです"))
    return 0


def main(argv: list[str] | None = None) -> int:
    given = sys.argv[1:] if argv is None else argv
    args = _parser().parse_args(given)
    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, lambda *_: sys.exit(1))  # so that what is half written is removed
    work: Path | None = None
    try:
        if args.command == "inspect":
            print("束は作った時のままです(中身は鍵がないと確かめられません)\n" + sealed.describe(sealed.read_index(args.directory)))
            return 0
        work = private.enter(given)
        return _run(args, work)
    except BackupRefused as refused:
        print(f"拒否しました: {refused}", file=sys.stderr)
    except OSError as error:
        print(f"できませんでした: {type(error).__name__}: {error.strerror}", file=sys.stderr)
    finally:
        if work is not None:
            private.leave(work)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
