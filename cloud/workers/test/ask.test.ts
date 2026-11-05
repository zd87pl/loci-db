import { describe, expect, it } from "vitest";
import { changesAnswer, isPlural, whereAnswer } from "../src/ask";
import type { Change, Observation } from "../src/types";

const NOW = 1_700_000_000_000;
const H = 3_600_000;

function obs(o: Partial<Observation> & { label: string }): Observation {
  return {
    id: "o", frame: "map", room: null, x: 0, y: 0, z: 0, t: NOW, confidence: 0.9, device_id: null,
    metadata: {}, media: null, rev: 1, ...o,
  };
}

function change(c: Partial<Change> & { kind: Change["kind"]; label: string }): Change {
  return { room: null, t: NOW, first_seen: NOW, position: [0, 0, 0], previous_position: null, distance_m: null, ...c };
}

describe("isPlural", () => {
  it("treats plural labels, including plural-only nouns, as plural", () => {
    for (const w of ["keys", "glasses", "scissors", "headphones", "skis", "bottles", "cups", "sunglasses"]) {
      expect(isPlural(w), w).toBe(true);
    }
  });
  it("keeps singular, mass and -ss nouns singular", () => {
    for (const w of ["bus", "glass", "wine glass", "cup", "gas", "lens", "news", "cactus", "tennis", "dress", "cell phone"]) {
      expect(isPlural(w), w).toBe(false);
    }
  });
  it("goes by the last word of a multi-word label", () => {
    expect(isPlural("car keys")).toBe(true);
    expect(isPlural("sports ball")).toBe(false);
  });
});

describe("whereAnswer agreement", () => {
  it("uses plural verbs and pronouns for plural labels", () => {
    const sightings = [
      obs({ label: "keys", room: "hallway", t: NOW - 2 * H }),
      obs({ label: "keys", room: "bedroom", t: NOW - 5 * H }),
    ];
    expect(whereAnswer("keys", "keys", sightings, NOW)).toBe(
      "Your keys were last seen in the hallway, 2 hours ago. Before that they were in the bedroom, 5 hours ago.",
    );
  });
  it("keeps singular wording for singular labels, including singular-s words", () => {
    const cup = [obs({ label: "cup", room: "kitchen", t: NOW - H }), obs({ label: "cup", room: "office", t: NOW - 3 * H })];
    expect(whereAnswer("cup", "cup", cup, NOW)).toBe(
      "Your cup was last seen in the kitchen, 1 hour ago. Before that it was in the office, 3 hours ago.",
    );
    expect(whereAnswer("bus", "bus", [obs({ label: "bus", room: "garage" })], NOW)).toBe("Your bus was last seen in the garage, just now.");
    expect(whereAnswer("glass", "glass", [obs({ label: "glass", room: "kitchen" })], NOW)).toBe("Your glass was last seen in the kitchen, just now.");
  });
  it("agrees with the spoken plural even when it resolves to a singular label", () => {
    expect(whereAnswer("bottles", "bottle", [obs({ label: "bottle", room: "kitchen" })], NOW)).toBe("Your bottle was last seen in the kitchen, just now.");
    expect(whereAnswer("mugs", "cup", [obs({ label: "cup", room: "kitchen" })], NOW)).toBe(
      "Your mugs (I track it as a cup) were last seen in the kitchen, just now.",
    );
  });
  it("keeps the low-confidence lead with plural agreement", () => {
    expect(whereAnswer("glasses", "glasses", [obs({ label: "glasses", room: "den", confidence: 0.4 })], NOW)).toBe(
      "I think your glasses were last seen in the den, just now.",
    );
  });
});

describe("changesAnswer dedupe", () => {
  it("lists each new label once, newest first", () => {
    const changes = [
      change({ kind: "new", label: "cup", t: NOW - 60_000 }),
      change({ kind: "new", label: "cup", t: NOW - 30_000 }),
      change({ kind: "new", label: "glasses", t: NOW - 45_000 }),
    ];
    expect(changesAnswer(changes, null)).toBe("Recent changes: new: cup, glasses.");
  });
  it("keeps the newest sighting per moved label", () => {
    const changes = [
      change({ kind: "moved", label: "cup", t: NOW - 60_000, distance_m: 1.2 }),
      change({ kind: "moved", label: "cup", t: NOW - 10_000, distance_m: 2.4 }),
      change({ kind: "moved", label: "laptop", t: NOW - 20_000, distance_m: 0.8 }),
      change({ kind: "new", label: "cup", t: NOW - 5_000 }),
    ];
    expect(changesAnswer(changes, "kitchen")).toBe(
      "Recent changes in the kitchen: the cup moved about 2.4 metres; the laptop moved about 0.8 metres; new: cup.",
    );
  });
  it("still reports nothing when there are no new or moved labels", () => {
    expect(changesAnswer([change({ kind: "seen", label: "cup" })], null)).toBe("Nothing has changed recently.");
  });
});
