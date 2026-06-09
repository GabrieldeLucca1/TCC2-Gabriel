import { useState, useCallback } from "react";

export default function TestCheckbox() {
  const [compareIds, setCompareIds] = useState<number[]>([]);
  const canAddCompare = compareIds.length < 3;

  const onToggleCompare = useCallback((id: number) => {
    setCompareIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : prev.length < 3 ? [...prev, id] : prev,
    );
  }, []);

  const items = [{ id: 1 }, { id: 2 }, { id: 3 }, { id: 4 }];

  return (
    <div>
      {items.map((item) => (
        <input
          key={item.id}
          type="checkbox"
          checked={compareIds.includes(item.id)}
          disabled={!compareIds.includes(item.id) && !canAddCompare}
          onChange={() => onToggleCompare(item.id)}
        />
      ))}
      <p>Selected: {compareIds.join(", ")}</p>
    </div>
  );
}