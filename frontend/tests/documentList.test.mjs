import assert from "node:assert/strict";
import test from "node:test";
import { prependUniqueDocument, replaceDocumentById } from "../src/documentList.ts";

const existing = { id: "doc-1", name: "original.pdf", status: "indexed", uploaded_at: "now" };
const other = { id: "doc-2", name: "other.pdf", status: "indexed", uploaded_at: "then" };

test("duplicate POST responses do not add a second document row", () => {
  const updated = { ...existing, name: "original.pdf" };
  const result = prependUniqueDocument([existing, other], updated);

  assert.equal(result.length, 2);
  assert.equal(result[0].id, existing.id);
  assert.equal(result[1].id, other.id);
});

test("replacement updates the existing row by ID without adding another row", () => {
  const replacement = { ...existing, status: "indexed", uploaded_at: "later" };
  const result = replaceDocumentById([existing, other], replacement);

  assert.equal(result.length, 2);
  assert.equal(result[0], replacement);
  assert.equal(result[1], other);
});
