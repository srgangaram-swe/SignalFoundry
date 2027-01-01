import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { ResearchClient } from "../src/api";
import { App } from "../src/App";
import { catalog, json } from "./fixtures";

const button = (name: string) => screen.getByRole("button", { name });

it("keeps theme changes out of the research workflow and respects both visibility and manual pause", async () => {
  const transport = vi.fn(async (url: RequestInfo | URL) =>
    json(
      url === "/api/v1/catalog"
        ? catalog
        : { schema_version: "1.0.0", jobs: [] },
    ),
  );
  const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(false);
  try {
    const { container } = render(
      <App client={new ResearchClient(transport)} />,
    );
    const editor = await screen.findByRole("textbox");
    fireEvent.change(editor, { target: { value: "unfinished edit" } });
    expect(button("Dark theme")).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(button("Matrix theme"));
    expect(button("Matrix theme")).toHaveAttribute("aria-pressed", "true");
    const rain = container.querySelector(".matrix-rain");
    expect(rain).toHaveAttribute("aria-hidden", "true");
    expect(rain).toHaveAttribute("data-paused", "false");
    function hide(value: boolean) {
      hidden.mockReturnValue(value);
      fireEvent(document, new Event("visibilitychange"));
    }
    hide(true);
    expect(rain).toHaveAttribute("data-paused", "true");
    hide(false);
    expect(rain).toHaveAttribute("data-paused", "false");
    fireEvent.click(button("Pause rain"));
    hide(true);
    hide(false);
    expect(rain).toHaveAttribute("data-paused", "true");
    fireEvent.click(button("Resume rain"));
    expect(rain).toHaveAttribute("data-paused", "false");
    fireEvent.click(button("Light theme"));
    expect(rain).not.toBeInTheDocument();
    expect(button("Light theme")).toHaveAttribute("aria-pressed", "true");
    expect(editor).toHaveValue("unfinished edit");
    expect(transport).toHaveBeenCalledTimes(2);
  } finally {
    hidden.mockRestore();
  }
});
