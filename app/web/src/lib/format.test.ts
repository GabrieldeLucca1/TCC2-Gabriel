import { describe, it, expect } from "vitest";
import { formatPrice, starsText, PROVIDER_COLORS, PROVIDER_BG_LIGHT } from "./format";

describe("formatPrice", () => {
  it("formats USD >= $1 as whole dollars", () => {
    expect(formatPrice(100, "USD", 5.5)).toBe("US$ 100");
    expect(formatPrice(1234, "USD", 5.5)).toBe("US$ 1,234");
  });

  it("formats USD < $1 with 4 decimal places", () => {
    expect(formatPrice(0.1234, "USD", 5.5)).toBe("US$ 0.1234");
    expect(formatPrice(0.0001, "USD", 5.5)).toBe("US$ 0.0001");
  });

  it("formats BRL >= R$1 as whole reais", () => {
    expect(formatPrice(100, "BRL", 5.0)).toBe("R$ 500");
  });

  it("formats BRL < R$1 with 4 decimal places", () => {
    expect(formatPrice(0.01, "BRL", 5.0)).toBe("R$ 0.0500");
  });

  it("handles zero correctly", () => {
    expect(formatPrice(0, "USD", 5.5)).toBe("US$ 0.0000");
    expect(formatPrice(0, "BRL", 5.5)).toBe("R$ 0.0000");
  });

  it("applies exchange rate for BRL", () => {
    const usd = 10;
    const rate = 5.5;
    const result = formatPrice(usd, "BRL", rate);
    expect(result).toBe("R$ 55");
  });

  it("does not apply exchange rate for USD", () => {
    const result = formatPrice(10, "USD", 999);
    expect(result).toBe("US$ 10");
  });
});

describe("starsText", () => {
  it("renders 5 full stars", () => {
    expect(starsText(5)).toBe("★★★★★");
  });

  it("renders 0 full stars", () => {
    expect(starsText(0)).toBe("☆☆☆☆☆");
  });

  it("renders 3 full, 2 empty", () => {
    expect(starsText(3)).toBe("★★★☆☆");
  });

  it("floors fractional stars", () => {
    expect(starsText(3.7)).toBe("★★★☆☆");
    expect(starsText(4.9)).toBe("★★★★☆");
  });

  it("always outputs exactly 5 characters", () => {
    for (let i = 0; i <= 5; i++) {
      expect(starsText(i)).toHaveLength(5);
    }
  });
});

describe("PROVIDER_COLORS", () => {
  it("has colors for AWS, Azure, GCP", () => {
    expect(PROVIDER_COLORS["AWS"]).toBeDefined();
    expect(PROVIDER_COLORS["Azure"]).toBeDefined();
    expect(PROVIDER_COLORS["GCP"]).toBeDefined();
  });

  it("colors are valid hex", () => {
    for (const color of Object.values(PROVIDER_COLORS)) {
      expect(color).toMatch(/^#[0-9A-Fa-f]{6}$/);
    }
  });
});

describe("PROVIDER_BG_LIGHT", () => {
  it("has entries for all major providers", () => {
    expect(PROVIDER_BG_LIGHT["AWS"]).toBeDefined();
    expect(PROVIDER_BG_LIGHT["Azure"]).toBeDefined();
    expect(PROVIDER_BG_LIGHT["GCP"]).toBeDefined();
  });

  it("each entry contains Tailwind classes", () => {
    for (const classes of Object.values(PROVIDER_BG_LIGHT)) {
      expect(classes).toContain("bg-");
      expect(classes).toContain("text-");
    }
  });
});
