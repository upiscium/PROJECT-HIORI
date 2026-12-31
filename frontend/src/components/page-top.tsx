import { clsx } from "clsx";
import type { ReactNode } from "react";

/** The page's name is read out, not shown: the menu marks the page one is on. */
export function PageTop({ title, children }: { title: string; children?: ReactNode }) {
  return <div className={clsx("top", !children && "only")}><h2 className="spoken">{title}</h2>{children}</div>;
}
