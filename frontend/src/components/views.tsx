"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const VIEWS = [
  ["会話", "/chat"],
  ["記憶", "/memory"],
  ["睡眠", "/sleep"],
  ["学習", "/adapters"],
  ["デバッグ", "/debug"],
];

export function Views() {
  const path = usePathname();
  return (
    <nav className="views" aria-label="画面">
      {VIEWS.map(([label, href]) => (
        <Link key={href} href={href} aria-current={path === href ? "page" : undefined}>{label}</Link>
      ))}
    </nav>
  );
}
