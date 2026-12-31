import { clsx } from "clsx";
import type { HTMLAttributes } from "react";

export function Badge({ className, tone = "idle", ...props }: HTMLAttributes<HTMLSpanElement> & { tone?: "idle" | "busy" | "plain" }) {
  return <span className={clsx("word", tone !== "plain" && tone, className)} {...props} />;
}
