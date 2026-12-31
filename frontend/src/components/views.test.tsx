import { render, screen } from "@testing-library/react";
import React from "react";
import { expect, it, vi } from "vitest";
import { Views } from "./views";

vi.mock("next/navigation", () => ({ usePathname: () => "/memory" }));

it("marks the page one is on, and only that one", () => {
  render(<Views />);
  expect(screen.getAllByRole("link").map((link) => link.textContent)).toEqual(["会話", "デバッグ", "記憶", "睡眠", "学習", "評価"]);
  expect(screen.getAllByRole("link").filter((link) => link.getAttribute("aria-current") === "page").map((link) => link.textContent)).toEqual(["記憶"]);
});
