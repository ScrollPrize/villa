import React from "react";
import Link from "@docusaurus/Link";
import Details from "@theme/Details";
import useAtlasData from "./useAtlasData";
import { neuroglancerUrl } from "./dataAccess";
import eligibility from "@site/src/data/prizeEligibility.json";

// EligibleVolumes — the prize-eligible volume list for one prize, rendered as
// a collapsed <details> block on the prizes page.
//
// Each scroll lists eligible volume IDs in display order. The original comes
// first because it defines the 3D Ink Detection evaluation region.
// Fall back to raw IDs until the data catalog resolves the links.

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
          {summary} ({entries.length}{entries.some(e => e.volumes.length > 1) ? " scrolls" : ""})
        </summary>
      }
    >
      <ol>
        {entries.map(({ scroll, volumes }) => {
          const s = byId.get(scroll);
          const scans = s?.scans || [];
          return (
            <li key={scroll}>
              <Link to={`/data_browser/${scroll}`}>{s?.label || scroll}</Link>
              {volumes.map((id, i) => {
                const scan = scans.find(scan => scan.volumes?.some(v => v.id === id));
                const v = scan?.volumes.find(v => v.id === id);
                const ng = v && neuroglancerUrl(v.zarr, `${s.display} ${id}`);
                const original = i === 0;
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
