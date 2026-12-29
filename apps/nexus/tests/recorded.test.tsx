import { render, fireEvent, screen, within } from "@testing-library/react";
import { it, expect, vi } from "vitest";
import { RecordedResults } from "../src/RecordedResults";
import { PaperConsole } from "../src/PaperConsole";
import { ResearchClient } from "../src/api";
import { trained } from "./minuteFixture";

const click = (name: string | RegExp) =>
  fireEvent.click(screen.getByRole("button", { name }));

it("reprices the two books without altering recorded outcomes or requesting a fit", () => {
  const open = vi.fn();
  render(<RecordedResults open={open} />);
  const chart = () => screen.getByRole("img").getAttribute("aria-label");
  expect(chart()).toContain("$1.2623");
  expect(screen.getByText(/0 of 40 stock-days/)).toBeVisible();
  expect(screen.getByText("$2.20")).toBeVisible();
  expect(screen.getByText("$3.49")).toBeVisible();
  expect(chart()).toContain("$0.9683");
  const table = within(
    screen.getByRole("region", { name: "Recorded strategy outcomes" }),
  );
  expect(table.getByText("$1.2623")).toBeVisible();
  const slider = screen.getByRole("slider");
  fireEvent.change(slider, { target: { value: "20" } });
  expect(chart()).toContain("−$0.0578");
  expect(table.getByText("$1.2623")).toBeVisible();
  fireEvent.change(slider, { target: { value: "0" } });
  expect(chart()).toContain("$3.6155");
  click("4 stocks with SPY");
  fireEvent.change(screen.getByLabelText("Recorded model"), {
    target: { value: "band" },
  });
  expect(screen.getByText(/Both approaches finished even/)).toBeVisible();
  click("6 industry stocks");
  expect(chart()).toContain("$0.2700");
  click("9 earlier stocks");
  expect(screen.getByText(/0 of 36 stock-days/)).toBeVisible();
  expect(screen.getByText("2% of starting equity")).toBeVisible();
  expect(screen.getByText(/fell short of \$10/)).toBeVisible();
  expect(screen.getByText("$0.99")).toBeVisible();
  expect(screen.getByText(/BAC · F · T/)).toBeVisible();
  click(/Daily · 12 runs/);
  expect(screen.getByText("42.07%")).toBeVisible();
  expect(screen.getByText("3.95%")).toBeVisible();
  expect(screen.getByText("-2.08 to 3.76 bp")).toBeVisible();
  expect(screen.getAllByText(/Matched passive return 52.68%/)).toHaveLength(2);
  click(/Intraday · 19/);
  click(/Run a new comparison/);
  expect(open).toHaveBeenCalledTimes(1);
});

it("keeps recorded evidence separate from the selected local experiment", async () => {
  history.replaceState(null, "", "#results");
  const transport = vi.fn(async () => Response.json(trained));
  render(<PaperConsole client={new ResearchClient(transport)} />);
  expect(await screen.findByText("What survives trading costs?")).toBeVisible();
  click(/Run a new comparison/);
  expect(screen.getByText("Run rolling study")).toBeVisible();
  expect(screen.queryByText("What survives trading costs?")).toBeNull();
  click("Recorded results");
  expect(transport).toHaveBeenCalledTimes(1);
  history.replaceState(null, "", "/");
});
