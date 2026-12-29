// jinx_client.mjs — lichtgewicht ES-module (Node.js, geen dependencies) voor het JNX JSON-contract.
// Gebruik: node integrations/jinx_client.mjs [pad/naar/jinx] [bestand.jnx]
// Veiligheid: geen eval, geen Function(), geen innerHTML. JSON wordt uitsluitend met JSON.parse
// gelezen en daarna strikt gevalideerd (grootte, type, verplichte velden).

import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";

const MAX_JSON_BYTES = 1 << 20; // 1 MiB

export function parseJinxJson(text) {
  if (typeof text !== "string") throw new TypeError("JNX-uitvoer moet tekst zijn");
  if (Buffer.byteLength(text, "utf8") > MAX_JSON_BYTES) throw new RangeError("JNX-JSON groter dan 1 MiB geweigerd");
  const doc = JSON.parse(text); // gooit bij ongeldige JSON; voert nooit code uit
  if (doc === null || typeof doc !== "object" || Array.isArray(doc)) throw new TypeError("JNX-JSON moet een object zijn");
  if (doc.versie !== 1) throw new TypeError("onbekende JNX-JSON-versie");
  for (const veld of ["gebruiker", "melding", "html"]) {
    if (typeof doc[veld] !== "string") throw new TypeError("veld '" + veld + "' moet een string zijn");
  }
  if (!Number.isInteger(doc.bezoekers) || doc.bezoekers < 0) throw new TypeError("veld 'bezoekers' moet een geheel getal >= 0 zijn");
  return doc;
}

// Browser-veilig tonen: alleen textContent, nooit innerHTML.
export function toonAlsTekst(element, waarde) {
  element.textContent = String(waarde);
}

export function runJinx(jinxBin, bestand) {
  const r = spawnSync(jinxBin, ["run", bestand], { encoding: "utf8", timeout: 120000, maxBuffer: MAX_JSON_BYTES });
  if (r.error) throw r.error;
  if (r.status !== 0) throw new Error("jinx run mislukte (exit " + r.status + "): " + r.stderr);
  const regels = r.stdout.split(/\r?\n/).filter((x) => x.trim() !== "");
  return parseJinxJson(regels[regels.length - 1] ?? "");
}

const hier = path.dirname(fileURLToPath(import.meta.url));
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const jinxBin = process.argv[2] || path.join(hier, "..", "target", "release", "jinx");
  const bestand = process.argv[3] || path.join(hier, "js_bridge.jnx");
  const doc = runJinx(jinxBin, bestand);
  // Simulatie van een DOM-element: textContent houdt markup als platte tekst.
  const nepElement = { textContent: "" };
  toonAlsTekst(nepElement, doc.melding);
  console.log("JSON geldig, versie", doc.versie);
  console.log("gebruiker:", doc.gebruiker);
  console.log("melding als tekst:", nepElement.textContent);
  console.log("bezoekers:", doc.bezoekers);
  console.log("html (door JNX ge-escaped):", doc.html);
}
