import { clsx } from "clsx";
import type { ReactNode } from "react";

export function Card({ title, aside, wide, children }: { title: string; aside?: ReactNode; wide?: boolean; children: ReactNode }) {
  return (
    <section className={clsx("card", wide && "wide")} aria-label={title}>
      <h3 className="head"><span>{title}</span>{aside}</h3>
      {children}
    </section>
  );
}

/** The one line a page shows where its results will be. */
export function EmptyCard({ children }: { children: ReactNode }) {
  return <div className="cards"><p className="card none wide" role="status">{children}</p></div>;
}
