import {mkdir, readFile, rm, writeFile} from "node:fs/promises";
import {fileURLToPath} from "node:url";

const root = new URL("../", import.meta.url);
const manifest = JSON.parse(await readFile(new URL(".openai/hosting.json", root), "utf8"));
if (!manifest.project_id || manifest.static) throw new Error("Select the existing Sites Worker project before packaging.");
await rm(new URL("dist/", root), {recursive: true, force: true});
const target = new URL("dist/server/", root);
await mkdir(target, {recursive: true});
const source = await readFile(new URL("hosting/atlas-worker.mjs", root), "utf8");
await writeFile(new URL("index.js", target), source);
await mkdir(new URL("dist/.openai/",root), {recursive:true});
await writeFile(new URL("dist/.openai/hosting.json",root), JSON.stringify(manifest));
console.log("Built", fileURLToPath(new URL("index.js",target)));
