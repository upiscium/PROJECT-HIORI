import type { ReactNode } from "react";
import type { Failure } from "@/lib/failure";

export function Alert({ failure, children }: { failure: Failure; children?: ReactNode }) {
  return (
    <div className="alert" role="alert">
      <b>{failure.title}</b>
      {failure.cause ? <p>{failure.cause}</p> : null}
      {failure.raw ? <details><summary>サーバーの文</summary><p className="raw">{failure.raw}</p></details> : null}
      {children}
    </div>
  );
}

export function Wait({ children }: { children: string }) {
  return <div className="wait" role="status" aria-label={children}><i aria-hidden="true" /><span>{children}</span></div>;
}
