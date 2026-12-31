import React from "react";
import { CharacterItem } from "../api";
import { UserCheck, Shield } from "lucide-react";

interface Props {
  characters: CharacterItem[];
}

export const CharacterReferenceViewer: React.FC<Props> = ({ characters }) => {
  if (!characters || characters.length === 0) return null;

  return (
    <div className="bg-zinc-900 border border-zinc-800 rounded-2xl p-4 shadow-sm">
      <div className="flex items-center gap-2 mb-3">
        <UserCheck className="w-4 h-4 text-indigo-400" />
        <h4 className="text-xs font-semibold text-zinc-200">Character Identity Anchors</h4>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {characters.map((char) => (
          <div key={char.character_id} className="bg-zinc-950 p-3 rounded-xl border border-zinc-800/80 text-xs">
            <div className="flex items-center justify-between mb-1.5">
              <span className="font-bold text-white">{char.name}</span>
              <span className="text-[10px] bg-zinc-800 text-zinc-300 px-2 py-0.5 rounded-full font-mono">
                seed: {char.fixed_seed}
              </span>
            </div>
            <p className="text-zinc-400 text-[11px] mb-1">
              <span className="text-zinc-300 font-medium">Anatomy: </span>
              {char.anatomy_identifiers}
            </p>
            {char.clothing && (
              <p className="text-zinc-400 text-[11px]">
                <span className="text-zinc-300 font-medium">Apparel: </span>
                {char.clothing}
              </p>
            )}
          </div>
        ))}
      </div>
    </div>
  );
};
