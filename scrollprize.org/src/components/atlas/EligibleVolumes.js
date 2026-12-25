import React from "react";
import Link from "@docusaurus/Link";
import Details from "@theme/Details";
import useAtlasData from "./useAtlasData";
import { neuroglancerUrl } from "./dataAccess";
import eligibility from "@site/src/data/prizeEligibility.json";

// EligibleVolumes — the prize-eligible volume list for one prize, rendered as
// a collapsed <details> block on the prizes page.
//
// src/data/prizeEligibility.json is the source of truth: a map from prize slug
// (the `id` in docs/34_prizes.md's `prizes:` frontmatter) to `{scroll, volume}`
// pairs with optional vctomo volume IDs for the same scan. `scroll` is redundant given
// the volume id but keeps the file human-readable and lets consumers detect a
// mismatched pair. Display names, scan names, and neuroglancer links are all
// resolved against the same index the data catalog uses (live
// metadata.min.json, falling back to the bundled build-time snapshot), so this
// list can never drift from the catalog. Until the index loads (or for a pair
// the index doesn't know), each entry falls back to its raw ids.

export default function EligibleVolumes({ prize, summary = "Eligible scroll volumes" }) {
  const { index } = useAtlasData();
  const entries = eligibility[prize] || [];
  const byId = new Map(((index && index.scrolls) || []).map((s) => [s.id, s]));

  // @theme/Details is the card-styled component MDX substitutes for a raw
  // <details> in markdown — using it keeps this block visually identical to
  // the page's other collapsibles.
  return (
    <Details
      summary={
        <summary>
          {summary} ({entries.length}{entries.some(e => e.vctomo) ? " scrolls" : ""})
        </summary>
      }
    >
      <ol>
        {entries.map(({ scroll, volume, vctomo = [] }) => {
          const s = byId.get(scroll);
          const scans = s?.scans || [];
          const scan = scans.find(scan => scan.volumes?.some(v => v.id === volume));
          return (
            <li key={`${scroll}/${volume}`}>
              <Link to={`/data_browser/${scroll}`}>{s?.label || scroll}</Link>
              {[volume, ...vctomo].map(id => {
                const v = scan?.volumes.find(v => v.id === id);
                const ng = v && neuroglancerUrl(v.zarr, `${s.display} ${id}`);
                const original = id === volume;
                return (
                  <React.Fragment key={id}>
                    {original ? " — " : " · "}
                    {ng ? (
                      <a href={ng} target="_blank" rel="noopener noreferrer">
                        {original ? scan.name || scan.id : id}
                      </a>
                    ) : (
                      <code>{id}</code>
                    )}
                  </React.Fragment>
                );
              })}
            </li>
          );
        })}
      </ol>
    </Details>
  );
}
