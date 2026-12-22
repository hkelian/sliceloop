(* ::Package:: *)

(* ::Section:: *)
(*SliceWrite: writers of the sliceloop problem-input format*)


(*
Three streaming primitives plus one convenience wrapper that emit the per-block
JSON layout read by sliceloop (see ../docs/input-format.md and
../src/sliceloop/schema.json); the Python mirror is src/sliceloop/writers.py.

  Get["/path/to/sliceloop/wolfram/SliceWrite.wl"]

Design points:
 - Each block is written to its own file the moment it is constructed, so
   memory peak is one block's tensor (not the whole problem).
 - Primitives are safe to call from inside ParallelTable: each kernel writes
   to a distinct filename and returns just the small <|"label"->..., "file"->...|>
   manifest entry.  Load the package on every kernel (ParallelNeeds or
   ParallelEvaluate[Get[...]]).
 - initial_active is given as 1-based Mathematica indices and subtracted by 1
   on serialisation.  This is the ONLY offset in the pipeline; every other
   layer is 0-based.
 - The problem file lists its sampled blocks under "sampled_blocks".
*)


BeginPackage["SliceWrite`"];

WriteConstantBlockFile::usage =
"WriteConstantBlockFile[dir, label, dim, values, prec] writes \
<dir>/blocks/const_<label>.json and returns the manifest entry \
<|\"label\" -> label, \"file\" -> relative path|>.  values is dim x dim x (N+1).";

WriteSampledBlockFile::usage =
"WriteSampledBlockFile[dir, label, dim, gridX, samples, initialActive, prec] \
writes <dir>/blocks/grid_<label>.json and returns the manifest entry.  samples \
is dim x dim x (N+1) x Length[gridX]; initialActive holds 1-based indices.";

WriteSliceProblemFile::usage =
"WriteSliceProblemFile[dir, name, objective, normalization, constantEntries, \
sampledEntries, prec] writes <dir>/<name> (e.g. \"problem.json\") from the \
manifest entries of the block writers.  An entry may carry \
\"initial_active_override\" -> {1-based indices}.";

WriteSliceProblem::usage =
"WriteSliceProblem[dir, SliceProblem[objective, normalization, {ConstantBlock[...], ...}, \
{SampledBlock[...], ...}], prec] writes every block file and problem.json in one \
call (everything held in memory: for small problems and tests).  \
ConstantBlock[<|\"label\", \"dim\", \"values\"|>], \
SampledBlock[<|\"label\", \"dim\", \"grid_x\", \"samples\", \"initial_active\"|>].";

SliceProblem::usage = "SliceProblem[objective, normalization, constantBlocks, sampledBlocks]: input of WriteSliceProblem.";
ConstantBlock::usage = "ConstantBlock[<|\"label\" -> ..., \"dim\" -> ..., \"values\" -> ...|>]: a constant block for WriteSliceProblem.";
SampledBlock::usage = "SampledBlock[<|\"label\" -> ..., \"dim\" -> ..., \"grid_x\" -> ..., \"samples\" -> ..., \"initial_active\" -> ...|>]: a sampled block for WriteSliceProblem.";

toJsonNumber::usage =
"toJsonNumber[x, prec] is the string the writers put in a JSON file for the number x: \
fixed point (no exponent) at prec significant digits; an integer as it is.  For callers \
that write their own files in the same number format.";

Begin["`Private`"];


(* ::Subsection:: *)
(*Numbers, filenames, export*)


nf[x_Integer, prec_] := x;
nf[x_, prec_] := NumberForm[SetPrecision[x, prec], prec, ExponentFunction -> (Null &)];

toJsonNumber[x_, prec_] := ToString@nf[x, prec];
toJsonNumberArray[xs_List, prec_] := toJsonNumber[#, prec] & /@ xs;

exportJson[file_, expr_] := If[
  StringEndsQ[file, ".json"],
  Export[file, expr, "JSON"],
  Throw["Expected .json extension: " <> ToString[file]]
];

ensureDirectory[dir_String] :=
  If[!DirectoryQ[dir], CreateDirectory[dir, CreateIntermediateDirectories -> True]];

(* sanitiseLabelForFilename["spin J=0"] = "spin_J_0".  Maps non-[A-Za-z0-9_.+-]
   characters to underscore and collapses runs of underscores.  The original
   label is preserved verbatim in problem.json; only the on-disk filename is
   sanitised. *)
sanitiseLabelForFilename[s_String] := StringReplace[
  StringTrim[s, "_"],
  {
    RegularExpression["[^A-Za-z0-9_.+\\-]"] -> "_",
    RegularExpression["_+"] -> "_"
  }
];


(* ::Subsection:: *)
(*Per-block JSON converters*)


(* Constant block: values is a 3D nested list (dim x dim x (N+1)) of numbers.
   Convert all leaves to high-precision strings. *)
toJsonConstantBlock[dim_Integer, values_, prec_] := <|
  "dim"    -> dim,
  "values" -> Map[toJsonNumber[#, prec] &, values, {3}]
|>;


(* Sampled block: samples is 4D (dim x dim x (N+1) x n_grid). *)
toJsonSampledBlock[dim_Integer, gridX_List, samples_,
                   initialActive1Based_List, prec_] :=
Module[{init0Based},
  (* 1-based Mathematica -> 0-based JSON.  Validate range while we're here. *)
  init0Based = (# - 1) & /@ initialActive1Based;
  If[!AllTrue[init0Based, IntegerQ[#] && 0 <= # < Length[gridX] &],
    Throw["WriteSampledBlockFile: initial_active contains out-of-range or "
          <> "non-integer index after 0-based conversion.  Grid length = "
          <> ToString[Length[gridX]] <> ", indices = "
          <> ToString[init0Based]]
  ];
  <|
    "dim"            -> dim,
    "grid_x"         -> toJsonNumberArray[gridX, prec],
    "samples"        -> Map[toJsonNumber[#, prec] &, samples, {4}],
    "initial_active" -> Sort[DeleteDuplicates[init0Based]]
  |>
];


(* ::Subsection:: *)
(*Streaming primitives \[LongDash] call from inside ParallelTable*)


WriteConstantBlockFile[dir_String, label_String, dim_Integer, values_, prec_] :=
Module[{relFile, absFile, json},
  ensureDirectory[FileNameJoin[{dir, "blocks"}]];
  relFile = "blocks/const_" <> sanitiseLabelForFilename[label] <> ".json";
  absFile = FileNameJoin[{dir, relFile}];
  json = toJsonConstantBlock[dim, values, prec];
  exportJson[absFile, json];
  <| "label" -> label, "file" -> relFile |>
];


WriteSampledBlockFile[dir_String, label_String, dim_Integer, gridX_List,
                      samples_, initialActive_List, prec_] :=
Module[{relFile, absFile, json},
  ensureDirectory[FileNameJoin[{dir, "blocks"}]];
  relFile = "blocks/grid_" <> sanitiseLabelForFilename[label] <> ".json";
  absFile = FileNameJoin[{dir, relFile}];
  json = toJsonSampledBlock[dim, gridX, samples, initialActive, prec];
  exportJson[absFile, json];
  <| "label" -> label, "file" -> relFile |>
];


WriteSliceProblemFile[dir_String, name_String, objective_List,
                      normalization_List, constantEntries_List,
                      sampledEntries_List, prec_] :=
Module[{absFile, normaliseEntry, json},
  ensureDirectory[dir];
  absFile = FileNameJoin[{dir, name}];

  (* If an entry carries an initial_active_override (1-based), translate to 0-based. *)
  normaliseEntry[entry_Association] := Module[{e = entry},
    If[KeyExistsQ[e, "initial_active_override"],
      e["initial_active_override"] =
        Sort[DeleteDuplicates[(# - 1) & /@ e["initial_active_override"]]]
    ];
    e
  ];

  json = <|
    "objective"       -> toJsonNumberArray[objective, prec],
    "normalization"   -> toJsonNumberArray[normalization, prec],
    "constant_blocks" -> normaliseEntry /@ constantEntries,
    "sampled_blocks"  -> normaliseEntry /@ sampledEntries
  |>;
  exportJson[absFile, json];
  absFile
];


(* ::Subsection:: *)
(*Convenience wrapper \[LongDash] for small problems and tests*)


sampledAssociation[SampledBlock[a_Association]] := a;

WriteSliceProblem[dir_String,
  SliceProblem[objective_List, normalization_List, constantBlocks_List, sampledBlocks_List],
  prec_] :=
Module[{cEntries, sEntries, problemFile, result},
  ensureDirectory[dir];

  cEntries = Map[
    Function[blk,
      WriteConstantBlockFile[dir, blk["label"], blk["dim"], blk["values"], prec]
    ],
    constantBlocks /. ConstantBlock[a_Association] :> a
  ];

  sEntries = Map[
    Function[blk,
      WriteSampledBlockFile[dir, blk["label"], blk["dim"],
        blk["grid_x"], blk["samples"], blk["initial_active"], prec]
    ],
    sampledAssociation /@ sampledBlocks
  ];

  problemFile = WriteSliceProblemFile[dir, "problem.json",
    objective, normalization, cEntries, sEntries, prec];

  result = <| "dir" -> dir, "problem_file" -> problemFile,
              "constant_entries" -> cEntries, "sampled_entries" -> sEntries |>;
  result
];


End[];
EndPackage[];
