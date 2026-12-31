import type { ReactNode } from "react";

export function PageTop({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="top"><h2>{title}</h2>{children}</div>;
}
