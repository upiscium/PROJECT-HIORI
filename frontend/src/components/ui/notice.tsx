import type { ReactNode } from "react";

export function Alert({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="alert" role="alert"><b>{title}</b>{children}</div>;
}

export function Wait({ children }: { children: string }) {
  return <div className="wait" role="status" aria-label={children}><i aria-hidden="true" />{children}</div>;
}
