// Use only the pinned upstream's source parser and chapter checks. Emit unaltered source units.
import { readFile, realpath } from "node:fs/promises";
import { createHash } from "node:crypto";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [snapshot, id] = process.argv.slice(2);
const library = path.join(snapshot, "data/library");
const { books } = JSON.parse(await readFile(path.join(library, "catalog.json"), "utf8"));
const book = books.find(entry => entry.id === id);
const originals = await realpath(path.join(library, book.originalFile));
const moduleUrl = name => pathToFileURL(path.join(snapshot, "server", name)).href;
const hash = bytes => createHash("sha256").update(bytes).digest("hex");
let sections;

if (book.format === "licensed-wikisource") {
  const { loadLicensedCollection } = await import(moduleUrl("local-book-licensed.ts"));
  ({ sections } = await loadLicensedCollection(originals, book));
} else {
  const { parseWikiStories } = await import(moduleUrl("local-book-wiki-stories.ts"));
  const parts = [];
  for (const item of book.originalFiles) {
    const bytes = await readFile(path.join(originals, item.file));
    if (hash(bytes) !== item.sha256) throw Error("Archived source page SHA-256 mismatch");
    parts.push({ item, raw: bytes.toString("utf8") });
  }
  sections = parseWikiStories(id, parts);
}
process.stdout.write(JSON.stringify(sections.map(section => ({
  id: section.id, title: section.title, url: section.url,
  text: section.units.map(unit => unit.text)
}))));
