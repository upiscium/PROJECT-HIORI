// @vitest-environment node
import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const ROOT = join(__dirname, "..", "..");
const read = (path: string) => readFileSync(join(ROOT, path), "utf8");

describe("night sky", () => {
  it("keeps the origin note in the script that is served, and the licence beside it", () => {
    const head = read("public/sky/sky.js").slice(0, 700);
    expect(head).toContain("d3-celestial 0.7.35, Copyright (c) 2015 Olaf Frohn, BSD 3-Clause");
    expect(head).toContain("VizieR V/137D");
    expect(read("public/sky/sky.LICENSE.txt")).toMatch(/^Copyright \(c\) 2015, Olaf Frohn/);
  });

  it("loads nothing from another site", () => {
    for (const file of ["sky.js", "sky.css"]) {
      expect(read(`public/sky/${file}`)).not.toMatch(/https?:|url\(|@import|fetch\(|XMLHttpRequest|importScripts/);
    }
  });

  it("is mounted once, in the layout that all pages share", () => {
    expect(read("src/app/layout.tsx").match(/src="\/sky\/sky\.js"/g)).toHaveLength(1);
  });

  it("is not hidden by a ground on body, and the old stars are gone", () => {
    const css = read("src/app/globals.css");
    expect(css).not.toMatch(/body::(before|after)/);
    const body = css.match(/^body \{[^}]*\}/m)?.[0];
    expect(body).toBeDefined();
    expect(body).not.toContain("background");
  });
});
