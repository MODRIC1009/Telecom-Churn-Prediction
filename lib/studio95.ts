import { Code, codes } from "./catalog";
export const choices = [
  "command",
  "economy",
  "graph",
  "stream",
  "placement",
  "world",
  "papers",
  "terrain",
  "strategy",
  "forecast",
  "predict",
  "drift",
  "policy",
  "privacy",
  "tests",
  "neural",
  "oracle",
  "universe",
  "scientist",
  "arena",
];
export type Layout95 = {
  version: 1;
  left: string;
  right: string;
  code: Code;
  other: Code;
  ratio: number;
  linked: boolean;
  height: number;
};
export const initial95: Layout95 = {
  version: 1,
  left: "economy",
  right: "placement",
  code: "ARE",
  other: "SAU",
  ratio: 50,
  linked: true,
  height: 78,
};
export function readLayout95(x: unknown, legacy = false): Layout95 {
  if (!x || typeof x !== "object" || Array.isArray(x)) throw Error("shape");
  const item = x as Record<string, unknown>;
  const keys = Object.keys(item);
  const old =
    legacy &&
    keys.length === 4 &&
    ["code", "left", "right", "ratio"].every((k) => keys.includes(k));
  if (
    !old &&
    (keys.length !== Object.keys(initial95).length ||
      !keys.every((k) => Object.hasOwn(initial95, k)))
  )
    throw Error("fields");
  const v = { ...initial95, ...item } as Layout95;
  if (
    v.version !== 1 ||
    !codes.includes(v.code) ||
    !codes.includes(v.other) ||
    !choices.includes(v.left) ||
    !choices.includes(v.right) ||
    !Number.isInteger(v.ratio) ||
    v.ratio < 30 ||
    v.ratio > 70 ||
    !Number.isInteger(v.height) ||
    v.height < 45 ||
    v.height > 100 ||
    typeof v.linked !== "boolean"
  )
    throw Error("layout");
  return v;
}
