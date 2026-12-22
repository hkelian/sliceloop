(* Mathematica counterpart of make_problem.py: build the toy outer_limits
   problem via wolfram/SliceWrite.wl, into ./problem_mma/. *)

Get[FileNameJoin[{DirectoryName[$InputFileName], "..", "..", "wolfram", "SliceWrite.wl"}]];

prec = 200;

(* f1(x) = 1 + x^4   f2(x) = x^2 + x^4/12 *)
gridX = SetPrecision[{1/100, 5/100, 1/10, 2/10, 4/10, 7/10, 9/10, 1, 104/100,
                      11/10, 13/10, 17/10, 25/10, 4, 7, 12, 25, 50, 100, 200}, prec];
f1[x_] := 1 + x^4;
f2[x_] := x^2 + x^4 / 12;

(* Build the samples tensor: dim=1, R=1, N+1=2 weights, n_grid=20.
   Shape [r][s][n][k] = [1][1][2][20]. *)
samples = {{{ f1 /@ gridX, f2 /@ gridX }}};

initialActive1Based = {1, 10, 20};   (* corresponds to 0-based [0, 9, 19] *)

outDir = FileNameJoin[{DirectoryName[$InputFileName], "problem_mma"}];

(* Clean any prior run. *)
If[DirectoryQ[outDir], DeleteDirectory[outDir, DeleteContents -> True]];

result = WriteSliceProblem[outDir,
  SliceProblem[
    {0, -1},        (* objective *)
    {1, 0},         (* normalization *)
    {},             (* no constant blocks *)
    {
      SampledBlock[<|
        "label"          -> "toy",
        "dim"            -> 1,
        "grid_x"         -> gridX,
        "samples"        -> samples,
        "initial_active" -> initialActive1Based
      |>]
    }
  ],
  prec
];

Print["Wrote ", result["problem_file"]];
Print["Constant entries: ", result["constant_entries"]];
Print["Sampled entries: ", result["sampled_entries"]];
