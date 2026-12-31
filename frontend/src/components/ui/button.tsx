import { clsx } from "clsx";
import type { ButtonHTMLAttributes } from "react";

/** `go` marks the one main action of a page. It is never filled with red: red reads as delete or stop. */
export function Button({ className, go, ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { go?: boolean }) {
  return <button className={clsx("btn", go && "go", className)} {...props} />;
}
