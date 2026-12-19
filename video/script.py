"""Narration script and visual direction for "Text In, Vector Out" (onnx2oracle explainer).

Conventions: one SCENES entry per Manim scene; `id` == Scene class name == scenes/<id.lower()>.py.
[[name]] = zero-width sync mark (time of the next spoken word). `visual` is direction only.

Colour roles (lib/theme.py):
  DOC    #F0AC5F  Hugging Face artifacts, the original transformer (core_ side)
  ROW    #58C4DD  bytes, tensors, numeric values, Oracle AI Database
  PROJ   #5CD0B3  what onnx2oracle adds (tokenizer node, pipeline nodes, final embedding), correct answers
  GRAPH  #9A72AC  graph/protobuf structure: tags, fields, nodes, edges
  HOT    #FC6255  the gap, failures, limits
  HILITE #FFFF00  emphasis
Shared visuals: scenes/_shared.py (HexRow, FileBar, StageStrip, GraphChain, NodeBox, oracle_db, TensorGrid).

Every number comes from video/facts.md (repo path:line) or video/facts-bytes.md (measured by
scripts in build/scratch/bytes/). Illustrative liberties are listed in the final report.
"""

TITLE = "Text In, Vector Out: ONNX, Byte by Byte, into Oracle"
SLUG = "onnx2oracle-explainer"
VOICE = "af_heart"
SPEED = 1.1
PRONUNCIATIONS = [
    (r"\bonnx2oracle\b", "onyx to oracle"),
    (r"\bDBMS_VECTOR\b", "D B M S vector"),
    (r"\bLOAD_ONNX_MODEL\b", "load onyx model"),
    (r"\bBERT\b", "Bert"),
    (r"\bonnxruntime\b", "onyx runtime"),
    (r"\bONNX\b", "onyx"),
    (r"\bonnx\b", "onyx"),
    (r"\bPL SQL\b", "P L sequel"),
    (r"\bMiniLM\b", "Mini L M"),
    (r"\bMPNet's\b", "M P net's"),
    (r"\bMPNet\b", "M P net"),
    (r"\bGELU\b", "G E L U"),
    (r"\bReduceMean\b", "reduce mean"),
    (r"\bReduceSum\b", "reduce sum"),
    (r"\bSqrt\b", "square root"),
    (r"\bUnsqueeze\b", "un-squeeze"),
    (r"\bunsqueezes\b", "un-squeezes"),
    (r"\bSentencePiece\b", "sentence piece"),
    (r"\bprotobuf\b", "proto buff"),
    (r"\bProtobuf\b", "proto buff"),
    (r"\bvarint\b", "var int"),
    (r"\bMS MARCO\b", "M S Marco"),
    (r"\bpytorch\b", "pie torch"),
    (r"\bPyTorch\b", "pie torch"),
    (r"\bsoftmaxes\b", "soft maxes"),
    (r"\btop-K\b", "top K"),
]

# --- Data blocks scenes import (`from script import FACTS`) -------------------------------
FACTS = {
    # facts-bytes.md §1 (s1_raw.out)
    "raw_bytes": 90_405_214,
    "head_hex": ["08", "07", "12", "07", "70", "79", "74", "6f", "72", "63", "68",
                 "1a", "05", "32", "2e", "35", "2e", "30", "3a", "c3", "f2", "8d", "2b"],
    "graph_len": 90_405_187,
    "graph_len_varint": ["c3", "f2", "8d", "2b"],
    "tail_hex": ["42", "02", "10", "0e"],          # opset_import: field 8, version 14
    "raw_ir_version": 7,
    "raw_opset": 14,
    "raw_nodes": 780,
    "raw_initializers": 101,
    "params": 22_565_376,
    "init_share_pct": 99.85,
    "rest_bytes": 139_320,
    "op_hist": [("Constant", 218), ("Add", 88), ("Shape", 58), ("Gather", 54), ("Unsqueeze", 54),
                ("MatMul", 48), ("Mul", 38), ("Sqrt", 31), ("ReduceMean", 26), ("Div", 25)],
    "softmax": 6, "erf": 6, "layers": 6,
    "first_node": ("Shape", "input_ids", "/Shape_output_0"),
    # facts-bytes.md §2
    "emb_name": "embeddings.word_embeddings.weight",
    "emb_dims": (30522, 384),
    "emb_bytes": 46_881_792,
    "emb_offset": 138_777,
    "emb_first_hex": ["00", "c0", "a3", "bc"],
    "emb_first_val": -0.019989013671875,
    "protobuf_limit": 2_147_483_648,               # onnx/checker.py:35-36
    # facts-bytes.md §3 (tokenizer graph)
    "tok_bytes": 231_881,
    "tok_vocab": 30_522,
    "tok_vocab_attr_bytes": 231_507,
    "tok_ir_version": 8,
    # facts-bytes.md §4-6 (augmented MiniLM-L6)
    "aug_bytes": 90_714_721,
    "aug_nodes": 820, "aug_pre": 1, "aug_core": 780, "aug_other": 39,
    "aug_other_pipeline": 13, "aug_other_constants": 26,
    "fox_tokens": ["[CLS]", "the", "quick", "brown", "fox", "[SEP]"],
    "fox_ids": [101, 1996, 4248, 2829, 4419, 102],
    "fox_first5": [0.002773, 0.033269, -0.000685, 0.042997, 0.036146],
    "pooled_norm": 6.7587,
    "sum_sq": 45.6802,
    "cos_king_queen": 0.6807,                      # local onnxruntime, facts-bytes.md §5
    "cos_king_banana": 0.3950,
    # facts.md (repo)
    "max_length": 512,                             # presets.py:21
    "oracle_norm": "1.000000058",                  # report:535 (1.000000057900899)
    "verify_ms": 630,                              # report:535
    "preflight_ms": 234,                           # report:215
    "rerank_scores": [("Berlin has a population of 3.7 million inhabitants.", 8.7906),
                      ("The Brandenburg Gate is a famous Berlin landmark.", -6.8454),
                      ("Bananas are a popular tropical fruit.", -11.1482)],   # README.md:152-160
    "rerank_query": "How many people live in Berlin?",
    "rerank_bytes": 91_525_488,                    # report:96
}

SCENES = [
    # ------------------------------------------------------------------ cold open
    {"id": "S00_ColdOpen", "title": "Cold open",
     "design": "Hero: one SQL line and the vector it returns. Opens on black with the CodeBlock. "
               "The 384 numbers are drawn as a tall strip of 384 thin ROW bars (heights = illustrative "
               "values) next to a DecimalNumber norm meter. Then the Oracle cylinder (oracle_db()) wraps "
               "everything, then the whole augmented graph (GraphChain) appears inside it as a teaser. "
               "Ends with four map labels, then fade to black.",
     "beats": [
        {"id": "b01",
         "text": "Here is one line of SQL. [[sql]]Give it the words hello world, and it hands back "
                 "[[vec]]three hundred and eighty-four numbers. Square them, add them up, take the root, "
                 "and you get [[norm]]exactly one.",
         "visual": "At start: CodeBlock (sql, centered, upper half) writes in line by line: "
                   "'SELECT VECTOR_EMBEDDING(' / '  ALL_MINILM_L6_V2' / '  USING 'hello world' AS DATA' / "
                   "') AS v FROM dual;' (first line must not start with spaces). At [[sql]]: highlight the "
                   "'hello world' span (CodeBlock.chars) in HILITE. At [[vec]]: the code shrinks to the top "
                   "and a strip of 384 thin vertical ROW bars sweeps in left to right (LaggedStart, 1.2 s), "
                   "caption Mono 'float32[384]'. At [[norm]]: a meter 'norm =' with DecimalNumber counting "
                   "up from 0 to 1.0000 via ValueTracker (1.0 s), number turns PROJ."},
        {"id": "b02",
         "text": "No Python service ran to make that vector. No [[api]]API call left the database. "
                 "The tokenizer, the transformer, the pooling and the normalization: [[inside]]every step "
                 "ran inside Oracle.",
         "visual": "At start: a faint 'Python service' box (MUTED outline) and an arrow to the right fade in "
                   "at left; a HOT cross (two lines) strikes it within the first sentence. At [[api]]: an "
                   "'API call' arrow leaving to the right gets the same HOT cross. At [[inside]]: oracle_db() "
                   "grows behind everything; four PROJ chips 'tokenizer', 'transformer', 'pooling', "
                   "'normalize' drop into the cylinder in sequence (use b.at_word for each word)."},
        {"id": "b03",
         "text": "That is possible because of a single file: [[file]]about ninety million bytes of ONNX, "
                 "assembled by a small open source tool called [[tool]]onnx2oracle.",
         "visual": "Clear the chips. At [[file]]: a document icon (rectangle with folded corner, ROW) labelled "
                   "Mono 'ALL_MINILM_L6_V2.onnx' and a counter '90,714,721 bytes' animating up from 0 "
                   "(ValueTracker, integer with commas). At [[tool]]: title T('onnx2oracle', HEADING, PROJ, "
                   "Mono font OK) writes above the file."},
        {"id": "b04",
         "text": "So let's open that file. [[bytes]]First the raw bytes. Then [[graph]]the tensors and the "
                 "graph they flow through. Then [[surgery]]the surgery that turns a Hugging Face model into "
                 "something a database can run.",
         "visual": "The file icon slides left and shrinks. At [[bytes]]: map label '1  The bytes' (ROW) fades "
                   "in on the right. At [[graph]]: '2  Tensors and graphs' (GRAPH). At [[surgery]]: "
                   "'3  The surgery' (PROJ), then immediately '4  Into Oracle' (ROW) below it on the word "
                   "'database'. Hold 1 s, fade everything to black."},
     ]},

    # ------------------------------------------------------------------ the gap
    {"id": "S01_TheGap", "title": "The gap",
     "design": "Two worlds, left and right. Left: a Hugging Face repo folder card (DOC) listing real file "
               "names. Right: oracle_db(). The space between is the gap (HOT dashed bracket). Ends with the "
               "GraphChain contract centered: pre_text string[1] -> ... -> embedding float32[384]. This "
               "chain is the recurring hero of Part 3 and must be built with GraphChain from _shared.",
     "beats": [
        {"id": "b01",
         "text": "Start with what Hugging Face actually gives you. A model repo holds [[onnx]]a transformer "
                 "exported to ONNX, and next to it, [[tok]]a tokenizer that lives in Python.",
         "visual": "At start: folder card titled 'sentence-transformers/all-MiniLM-L6-v2' (DOC) on the left "
                   "with Mono file lines 'onnx/model.onnx', 'tokenizer.json', 'vocab.txt', 'config.json', "
                   "'model.safetensors' writing in. At [[onnx]]: 'onnx/model.onnx' highlighted HILITE. At "
                   "[[tok]]: 'tokenizer.json' and 'vocab.txt' highlighted, with a small Chip 'Python' (DOC) "
                   "beside them."},
        {"id": "b02",
         "text": "The transformer never sees text. Its inputs are [[ids]]three grids of sixty-four bit "
                 "integers: token ids, an attention mask, and token type ids. Its output is [[hidden]]one "
                 "vector of three hundred and eighty-four numbers for every token.",
         "visual": "Folder card moves to the far left and shrinks to 0.85. Centre: NodeBox 'Transformer' (DOC). "
                   "At [[ids]]: three Mono input labels on its left: 'input_ids  int64[batch, seq]', "
                   "'attention_mask  int64[batch, seq]', 'token_type_ids  int64[batch, seq]', with arrows in. "
                   "At [[hidden]]: output arrow to the right labelled 'last_hidden_state  float32[batch, seq, 384]'."},
        {"id": "b03",
         "text": "Oracle's side of the deal is different. [[sql]]VECTOR_EMBEDDING hands the model a string, and "
                 "expects [[one]]one finished vector back. Nothing in between runs Python.",
         "visual": "Clear the input labels. oracle_db() appears on the right. At [[sql]]: a ROW arrow from "
                   "the cylinder labelled Mono \"'hello world'\" points toward the transformer. At [[one]]: a "
                   "return arrow labelled 'float32[384]' points back into the cylinder. A HOT dashed bracket "
                   "spans the gap between the string arrow and the transformer's int64 inputs, captioned "
                   "'string is not int64'."},
        {"id": "b04",
         "text": "So the missing pieces are clear. [[missing]]Tokenize inside the graph. Pool the tokens into "
                 "one vector. Normalize it. onnx2oracle bakes all three into [[contract]]one graph, with a "
                 "string input called pre text, and a float output called embedding.",
         "visual": "At [[missing]]: three HOT outline chips 'tokenize', 'pool', 'normalize' appear in the gap "
                   "one per sentence (b.at_word). At [[contract]]: everything clears and GraphChain() builds "
                   "centered, with Mono end labels 'pre_text  string[1]' on the left and "
                   "'embedding  float32[384]' on the right; the three chips' words turn PROJ as the matching "
                   "chain nodes light. Fade out at end."},
     ]},

    # ------------------------------------------------------------------ Part 1: bytes
    {"id": "S02_Protobuf", "title": "Protocol buffer tags",
     "design": "Open with play_chapter_card(self, 'Part 1', 'The bytes'). Hero: HexRow of the file's first "
               "23 bytes, large, centered (two rows if needed, keep order left-to-right). Below it a "
               "decode panel: the tag byte in binary split as [field bits | 3 wire bits] using GRAPH for the "
               "field number and HILITE for the wire type. Decoded values appear in ROW under their bytes, "
               "with a GRAPH brace over each field's span. This HexRow layout recurs in S03; build with "
               "_shared.HexRow.",
     "beats": [
        {"id": "b01",
         "text": "An ONNX file has no magic number and no custom container. It is [[proto]]a protocol buffer: "
                 "one serialized message called Model Proto. Here are [[hex]]its first twenty-three bytes.",
         "visual": "At start: a file icon (ROW) labelled 'model.onnx' fades in center. At [[proto]]: label "
                   "'ModelProto' (GRAPH, Mono) appears under it with caption 'protocol buffer' (MUTED). At "
                   "[[hex]]: the icon fades and HexRow(FACTS['head_hex']) types in byte by byte (LaggedStart, "
                   "about 1.5 s)."},
        {"id": "b02",
         "text": "Protobuf writes every field as a tag followed by a value. The tag packs two things: [[field]]"
                 "the field number, shifted left by three bits, and [[wire]]a wire type in the low three bits.",
         "visual": "At start: Tx formula 'tag = (field << 3) | wire' writes below the HexRow (use MathTex: "
                   "\\text{tag} = (\\text{field} \\ll 3)\\,|\\,\\text{wire}). At [[field]]: 'field' part "
                   "colours GRAPH. At [[wire]]: 'wire' part colours HILITE; a small legend: 'wire 0 = varint', "
                   "'wire 2 = length + bytes' (Mono, MUTED)."},
        {"id": "b03",
         "text": "The first byte is zero eight. In binary, [[one]]that is field one, wire type zero, a varint. "
                 "Field one is the IR version, and [[seven]]the next byte says seven.",
         "visual": "At start: cell 0 ('08') Indicates; under it binary '00001 000' appears with '00001' GRAPH "
                   "and '000' HILITE. At [[one]]: labels 'field 1' and 'varint' under the two bit groups. At "
                   "[[seven]]: cell 1 ('07') lights ROW and decoded chip 'ir_version = 7' appears below cells 0-1 "
                   "with a GRAPH brace."},
        {"id": "b04",
         "text": "Next comes one two: [[two]]field two, wire type two, so a length follows. Seven bytes later "
                 "we have [[pytorch]]the producer name, pytorch. Then one A gives field three, [[ver]]the "
                 "producer version, two point five point zero.",
         "visual": "Binary panel swaps (FadeOut/FadeIn) to '00010 010' for 0x12. At [[two]]: 'field 2', "
                   "'length-delimited'; cell 3 ('07') labelled 'len 7'. At [[pytorch]]: cells 4-10 recolor ROW "
                   "and the ASCII 'pytorch' appears under them; brace label 'producer_name'. At [[ver]]: cells "
                   "11-17 decoded: '1a' tag, len 5, '2.5.0'; brace label 'producer_version'."},
        {"id": "b05",
         "text": "Then three A. [[graph]]Field seven, length delimited. That is the graph, and everything else "
                 "in the file lives inside it.",
         "visual": "At start: cell 18 ('3a') Indicates, binary '00111 010'. At [[graph]]: label 'field 7  graph' "
                   "(GRAPH); cells 19-22 ('c3 f2 8d 2b') get a HILITE outline and a '?' caption 'length = ?' "
                   "that S03 answers. Hold, then fade all but HexRow cells 19-22 to black at end (S03 opens on "
                   "those four bytes)."},
     ]},

    {"id": "S03_Varints", "title": "Varints and field order",
     "design": "Hero: the four varint bytes blown up large, each split into a continuation bit (HOT) and 7 "
               "payload bits (ROW), then re-stacked least-significant group first into a 28-bit number that "
               "becomes 90,405,187. Then FileBar (from _shared) shows the file proportions: header, graph, "
               "trailing opset_import. FileBar recurs in S04.",
     "beats": [
        {"id": "b01",
         "text": "How long is the graph? The length is written as [[varint]]a varint: four bytes, c three, "
                 "f two, eight D, two B.",
         "visual": "Opens on HexRow cells 'c3 f2 8d 2b' (ROW) centered, growing to large size during the "
                   "first sentence. At [[varint]]: caption 'varint' (GRAPH). Each byte gets its 8-bit binary "
                   "under it as the narrator names it (b.at_word 'c', 'f', 'eight', 'two')."},
        {"id": "b02",
         "text": "Each byte spends its top bit on one question: [[more]]is there another byte after me? The "
                 "other [[seven]]seven bits are payload, and the groups are stacked least significant first.",
         "visual": "At [[more]]: the top bit of each binary group turns HOT, labels '1 1 1 0' under them, caption "
                   "'more?'; the last byte's 0 gets 'stop'. At [[seven]]: remaining 7 bits turn ROW; then the "
                   "four 7-bit groups slide down and re-stack in reverse order (2B's group leftmost) into one "
                   "28-bit binary string."},
        {"id": "b03",
         "text": "Stack them up and the graph length comes out to [[total]]ninety million, four hundred and five "
                 "thousand, one hundred and eighty-seven bytes. The whole file is only twenty-seven bytes "
                 "longer.",
         "visual": "At [[total]]: the 28-bit string turns into a DecimalNumber counting up to 90,405,187 "
                   "(ValueTracker, 1.2 s, commas). Then FileBar() appears below: a long GRAPH segment "
                   "'graph 90,405,187' flanked by a tiny 23-byte header segment on the left and a 4-byte "
                   "segment on the right (draw both tiny segments at a visible minimum width and label them "
                   "'23 bytes', '4 bytes'); caption 'file: 90,405,214 bytes'."},
        {"id": "b04",
         "text": "Those last four bytes are a surprise. [[opset]]Four two, zero two, one zero, zero E: field "
                 "eight, the opset import, which says [[fourteen]]operator set version fourteen. It sits after "
                 "the graph, because protobuf never promised field order on the wire.",
         "visual": "Zoom/Indicate the trailing 4-byte segment; HexRow(FACTS['tail_hex']) pops out above it. At "
                   "[[opset]]: decode labels '42 = field 8, len' , '02 = 2 bytes', '10 = version', '0e = 14'. At "
                   "[[fourteen]]: chip 'opset_import: version 14' (GRAPH). Then a small caption 'field 8 after "
                   "field 7' (MUTED). Fade to black."},
     ]},

    {"id": "S04_Weights", "title": "Weights are raw bytes",
     "design": "FileBar returns (same build as S03), then zooms into the graph: an initializer slab "
               "occupying 99.85% of the bar (ROW) vs a sliver for nodes and names (GRAPH). Hero: the word "
               "embedding table as a TensorGrid (rows x cols, labelled 30,522 x 384), then four bytes decoded "
               "into an IEEE-754 float: sign (HOT), exponent (GRAPH), mantissa (ROW).",
     "beats": [
        {"id": "b01",
         "text": "Inside the graph, [[init]]a hundred and one initializers hold the trained weights. They are "
                 "ninety-nine point eight five percent of the file. [[rest]]The entire program, every node and "
                 "every name, fits in the remaining hundred and forty kilobytes.",
         "visual": "At start: FileBar() fades in. At [[init]]: the graph segment splits; the initializer part "
                   "fills ROW with label '101 initializers  99.85%'. At [[rest]]: the sliver at the right end "
                   "lights GRAPH, a callout pointer labelled '780 nodes + names  139,320 bytes'."},
        {"id": "b02",
         "text": "The biggest one is the word embedding table: [[dims]]thirty thousand five hundred and twenty-two "
                 "rows, by three hundred and eighty-four columns, data type one, which means float thirty-two.",
         "visual": "FileBar fades. A TensorGrid (illustrative 24 x 12 cells) builds centered with Mono title "
                   "'embeddings.word_embeddings.weight'. At [[dims]]: brace labels '30,522 rows' (left) and "
                   "'384 cols' (top); then chip 'data_type = 1  FLOAT' (GRAPH) on the word 'type'."},
        {"id": "b03",
         "text": "Four bytes per number gives [[bytes]]forty-six point nine million bytes, stored as raw data. "
                 "They sit in the file [[offset]]starting at byte one hundred and thirty-eight thousand, seven "
                 "hundred and seventy-seven, byte for byte.",
         "visual": "At [[bytes]]: Tx '30{,}522 \\times 384 \\times 4 = 46{,}881{,}792' writes below the grid; "
                   "label 'raw_data' (Mono). At [[offset]]: the grid shrinks into a ROW slab on a returning "
                   "FileBar at the correct proportional position (starts at 138,777 of 90,405,214, ends at "
                   "47,020,569), with a HILITE tick and label 'offset 138,777'."},
        {"id": "b04",
         "text": "Take the first four bytes: zero zero, C zero, A three, B C. Read them [[little]]little endian, "
                 "split out [[sign]]the sign, the exponent and the mantissa, and you get [[value]]minus zero "
                 "point zero one nine nine. That is one weight, of one word.",
         "visual": "At start: HexRow(['00','c0','a3','bc']) large center. At [[little]]: the four cells reverse "
                   "order to 'bc a3 c0 00' (move, don't transform text). At [[sign]]: 32-bit binary appears "
                   "'1 01111001 01000111100000000000000' with sign HOT, exponent GRAPH, mantissa ROW and "
                   "labels; exponent and mantissa labels land on b.at_word('exponent'), ('mantissa'). At "
                   "[[value]]: Tx '= -0.019989' in ROW (large). Check the bits: 0xBCA3C000."},
        {"id": "b05",
         "text": "There is one hard ceiling. Protobuf refuses messages larger than [[limit]]two gigabytes, so big "
                 "models move their weights into [[sidecar]]external data files. onnx2oracle reads those "
                 "references, downloads the exact sidecars, and refuses any path that tries to escape the "
                 "onnx folder.",
         "visual": "At start: a horizontal scale bar 0..2 GiB with a HOT wall at the right end. At [[limit]]: "
                   "label '2 GiB protobuf limit' and a tiny ROW marker for MiniLM at 4.2% labelled '90.7 MB'. "
                   "At [[sidecar]]: a model.onnx icon sprouts a dashed arrow to a second icon 'model.onnx_data' "
                   "(ROW). On 'refuses': a third icon '../../etc' gets a HOT cross. Fade to black."},
     ]},

    # ------------------------------------------------------------------ Part 2: graphs
    {"id": "S05_Graph", "title": "Nodes wired by names",
     "design": "Open with play_chapter_card(self, 'Part 2', 'Tensors and graphs'). Hero: one NodeBox "
               "(GRAPH) with its three fields, then two nodes connected only by a matching name string; then "
               "a horizontal bar chart of the op histogram (top 6), bars ROW, MatMul/Softmax/Erf callouts "
               "in HILITE.",
     "beats": [
        {"id": "b01",
         "text": "A graph is a list of nodes. Each node names [[op]]an operator, [[ins]]the tensors it reads, "
                 "and [[outs]]the tensors it writes.",
         "visual": "At start: a column of 5 faint small NodeBoxes (GRAPH, illustrative) stacks in like a list. "
                   "Then one enlarges center into a NodeProto card. At [[op]]: field 'op_type: \"Shape\"' "
                   "appears. At [[ins]]: 'input: \"input_ids\"' with an incoming arrow. At [[outs]]: "
                   "'output: \"/Shape_output_0\"' with an outgoing arrow."},
        {"id": "b02",
         "text": "There are no pointers. [[edge]]An edge exists only because one node's output name matches "
                 "another node's input name. The very first node in this file is a Shape node, reading "
                 "[[first]]input ids.",
         "visual": "At [[edge]]: a second NodeBox 'Gather' appears to the right whose input string "
                   "'/Shape_output_0' matches; both strings flash HILITE and a GRAPH arrow Creates between "
                   "them. At [[first]]: caption 'node[0] of 780' under the Shape node, and 'input_ids' "
                   "Indicates."},
        {"id": "b03",
         "text": "The six-layer MiniLM transformer is [[count]]seven hundred and eighty of these nodes. Sort them "
                 "by operator and [[hist]]constants lead, then additions, shapes, gathers.",
         "visual": "Clear. At [[count]]: a doc_crowd-style grid of 780 tiny GRAPH squares (e.g. 39 x 20) fills "
                   "in, with a DecimalNumber counting to 780. At [[hist]]: squares regroup into horizontal "
                   "bars (Constant 218, Add 88, Shape 58, Gather 54, Unsqueeze 54, MatMul 48) with Mono labels "
                   "and counts; bars ROW."},
        {"id": "b04",
         "text": "Look closer and the architecture shows through. [[matmul]]Forty-eight matrix multiplies: "
                 "eight per layer, times six layers. [[softmax]]Six softmaxes, one attention per layer. "
                 "[[erf]]Six error functions, the heart of each GELU.",
         "visual": "At [[matmul]]: MatMul bar Indicates (HILITE) and Tx '48 = 8 \\times 6' appears beside it. "
                   "At [[softmax]]: chip 'Softmax  6' (HILITE outline). At [[erf]]: chip 'Erf  6' with "
                   "caption 'GELU'. Fade to black."},
     ]},

    {"id": "S06_Opsets", "title": "Opsets, domains, IR versions",
     "design": "Hero: a version timeline for ReduceMean (opset 1, 11, 13, 18) as a horizontal axis with "
               "tick dots, the 18 tick HILITE; above it two NodeBoxes showing the contract change (axes as "
               "attribute vs axes as input tensor). Then two domain lanes: '' (standard, GRAPH) and "
               "'ai.onnx.contrib' (PROJ). Ends with two 'halves' (DOC transformer, PROJ tokenizer) whose "
               "version badges must match.",
     "beats": [
        {"id": "b01",
         "text": "Operators change over time, so every model declares [[import]]which operator sets it uses: "
                 "a domain, and a version. The empty domain is standard ONNX.",
         "visual": "At start: CodeBlock-like Mono card 'opset_import' fades in. At [[import]]: entries "
                   "'domain: \"\"   version: 14' writes; on 'empty' the '\"\"' Indicates and label 'standard "
                   "ONNX' (GRAPH) appears."},
        {"id": "b02",
         "text": "Versions matter. In operator set eighteen, [[reduce]]ReduceMean stopped taking its axes as an "
                 "attribute and started taking them [[input]]as an input tensor. Same name, different contract.",
         "visual": "At start: timeline 'ReduceMean' with ticks 1, 11, 13, 18. At [[reduce]]: left NodeBox "
                   "'ReduceMean' with attribute tag 'axes=[1]' inside the box (opset 13). At [[input]]: right "
                   "NodeBox 'ReduceMean' with a second input arrow from a ROW tensor chip 'axes = [1]' "
                   "(opset 18); tick 18 HILITE."},
        {"id": "b03",
         "text": "Custom operators live in their own domains. The tokenizer onnx2oracle uses comes from "
                 "[[contrib]]ai dot onnx dot contrib, and Oracle's in-database runtime has to support it.",
         "visual": "Clear timeline. Two horizontal lanes: top lane label '\"\"' with standard ops (MatMul, "
                   "Add, Softmax) as small GRAPH NodeBoxes; at [[contrib]] bottom lane 'ai.onnx.contrib' "
                   "appears with one PROJ NodeBox 'BertTokenizer'. On 'Oracle's' a small oracle_db() icon "
                   "(scale 0.5 ok if label legible, else Chip 'Oracle runtime' ROW) ticks the lane."},
        {"id": "b04",
         "text": "There is also [[ir]]an IR version, the version of the file format itself. The raw model says "
                 "seven, the tokenizer graph says eight. Two halves of one graph must agree on all of this, which "
                 "is why the pipeline [[convert]]converts the transformer from fourteen to eighteen before "
                 "merging.",
         "visual": "At [[ir]]: two half-blocks: 'transformer' (DOC) badge 'IR 7 · opset 14' and 'tokenizer' "
                   "(PROJ) badge 'IR 8'. On 'agree' a HOT '!=' gap between them (draw with Tx '\\neq'). At "
                   "[[convert]]: transformer badge fades out and new badge 'IR 8 · opset 18' fades in (no text "
                   "Transform); the halves slide together. Fade to black."},
     ]},

    {"id": "S07_Shapes", "title": "One sentence, every shape",
     "design": "Hero: GraphChain() across the upper third (same build as S01), with a HILITE cursor moving "
               "along it; below the cursor the current tensor is drawn as a TensorGrid with its Mono shape "
               "label. Tensors: token ids row (6 cells with ids), [1,6] (same with a bracket), a 6x24 block "
               "labelled [1, 6, 384], a 1x24 strip [1, 384], and a final strip [384]. Use the real ids.",
     "beats": [
        {"id": "b01",
         "text": "Tensors are typed arrays with a shape, and shapes can be symbolic. The transformer's inputs "
                 "are declared as [[sym]]batch size by sequence length, names instead of numbers.",
         "visual": "At start: GraphChain() fades in at top. Below: a TensorGrid with '?' cells. At [[sym]]: "
                   "label Mono 'int64[batch_size, sequence_length]' with both names in GRAPH."},
        {"id": "b02",
         "text": "Follow one sentence. The quick brown fox becomes [[ids]]six token ids: one oh one for the start "
                 "marker, then the four words, then one oh two for the end.",
         "visual": "At start: Mono string \"'The quick brown fox'\" enters at the chain's left end (pre_text). "
                   "Cursor at the BertTokenizer node. At [[ids]]: six cells appear with tokens above "
                   "([CLS] the quick brown fox [SEP]) and ids inside (101 1996 4248 2829 4419 102); 101 and 102 "
                   "light HILITE on 'one oh one' and 'one oh two'. Shape label 'int64[6]'."},
        {"id": "b03",
         "text": "That is a flat vector of six. [[unsq]]Unsqueeze adds a batch axis: one by six. The transformer "
                 "turns it into [[hidden]]one by six by three eighty-four, one row per token.",
         "visual": "At [[unsq]]: cursor moves to Slice+Unsqueeze node; an outer bracket wraps the row; label "
                   "fades to '[1, 6]'. At [[hidden]]: cursor to Transformer; the row expands downward into a "
                   "6-row by 24-col TensorGrid (illustrative cell values, ROW shades) labelled "
                   "'float32[1, 6, 384]'; token labels stay on rows."},
        {"id": "b04",
         "text": "Mean pooling averages over the token axis, [[pool]]down to one by three eighty-four. With a "
                 "single sentence there is no padding, so a plain average is the right average. The vector's "
                 "length is [[len]]six point seven six.",
         "visual": "At [[pool]]: cursor to ReduceMean; the 6 rows collapse (slide together) into one strip "
                   "'float32[1, 384]'. On 'padding' a small caption 'no padding: mask is all ones' (MUTED). At "
                   "[[len]]: a ValueTracker meter '||v|| =' counts to 6.7587 (ROW)."},
        {"id": "b05",
         "text": "Divide by that length and [[unit]]the norm becomes one. A final squeeze drops the batch axis, "
                 "leaving [[final]]three hundred and eighty-four floats.",
         "visual": "At [[unit]]: cursor to L2 block; the meter counts down to 1.0000 and turns PROJ; strip cells "
                   "dim proportionally. At [[final]]: cursor to Squeeze; bracket disappears; label "
                   "'embedding  float32[384]' in PROJ; first values '0.0028  0.0333  -0.0007 ...' appear under "
                   "the strip. Fade to black."},
     ]},

    # ------------------------------------------------------------------ Part 3: surgery
    {"id": "S08_Tokenizer", "title": "Stages 1-2: download and tokenizer",
     "design": "Open with play_chapter_card(self, 'Part 3', 'The surgery'). StageStrip(active) from _shared "
               "sits at the top for S08-S11 (identical position and build). Hero: the BertTokenizer node as "
               "one big PROJ NodeBox with a 'vocab_file' attribute bar bursting into a scrolling vocab "
               "column; four output ports on its right.",
     "beats": [
        {"id": "b01",
         "text": "onnx2oracle builds its graph in six stages. [[strip]]Stage one downloads the transformer. It "
                 "[[prefer]]prefers the ONNX file the repo already ships, and only [[export]]falls back to "
                 "exporting from PyTorch, at operator set fourteen.",
         "visual": "At start: StageStrip builds left to right (six chips: '1 Download', '2 Tokenizer', "
                   "'3 Align', '4 Unsqueeze', '5 Merge', '6 Pool + L2'). At [[strip]]: chip 1 activates. At "
                   "[[prefer]]: center: folder card line 'onnx/model.onnx' with a PROJ check (drawn shape) and "
                   "arrow to a DOC NodeBox 'Transformer'. At [[export]]: a dashed MUTED alternative path "
                   "'PyTorch export  opset 14' below it."},
        {"id": "b02",
         "text": "Stage two is the clever part. [[gen]]onnxruntime extensions can turn a Hugging Face tokenizer "
                 "into an ONNX graph. For MiniLM, that graph is [[one]]a single node: BertTokenizer, in the "
                 "contrib domain.",
         "visual": "Chip 2 activates. At [[gen]]: Mono 'gen_processing_models(tokenizer, opset=14)' (CodeBlock "
                   "one line, python-ish OK) appears; 'tokenizer.json' (DOC) flies into it. At [[one]]: out "
                   "comes a single large NodeBox 'BertTokenizer' (PROJ) with domain tag 'ai.onnx.contrib'; "
                   "caption '1 node  231,881 bytes'."},
        {"id": "b03",
         "text": "The whole vocabulary rides inside that node: [[vocab]]thirty thousand five hundred and "
                 "twenty-two word pieces, packed into one string attribute. The graph emits [[outs]]input ids, "
                 "token type ids and an attention mask. Same ids as the Python tokenizer.",
         "visual": "At [[vocab]]: attribute row 'vocab_file  231,507 bytes' unfolds into a column of Mono "
                   "vocab entries ('[PAD]', '[UNK]', '[CLS]', '[SEP]', 'the', '##s', ...) scrolling, with a "
                   "counter to 30,522. At [[outs]]: four output ports: 'input_ids', 'token_type_ids', "
                   "'attention_mask', 'offset_mapping' (last MUTED). On 'Same ids': two id rows "
                   "'101 1996 4248 2829 4419 102' (one labelled 'HF', one 'ONNX') with a PROJ equals sign."},
        {"id": "b04",
         "text": "Not every tokenizer class is supported. [[mpnet]]MPNet's tokenizer raises an error, so the "
                 "pipeline [[fallback]]retries with BertTokenizerFast, which reads the same word piece vocabulary.",
         "visual": "Clear center. At [[mpnet]]: Chip 'MPNetTokenizerFast' (DOC) -> arrow -> HOT Stamp "
                   "'ValueError'. At [[fallback]]: a curved PROJ arrow to Chip 'BertTokenizerFast' (PROJ) -> "
                   "small BertTokenizer NodeBox. StageStrip stays; fade the rest at end."},
     ]},

    {"id": "S09_AlignUnsqueeze", "title": "Stages 3-4: align and unsqueeze",
     "design": "StageStrip at top (chip 3 then 4 active). Left half: tokenizer block (PROJ); right half: "
               "transformer block (DOC), each with version badges (reuse S06 badge style). Then a node-level "
               "zoom of the rename trick: BertTokenizer -> 'input_ids_raw' -> Slice -> 'input_ids_flat' -> "
               "Unsqueeze -> 'input_ids' -> (transformer). Tensor name strings are Mono chips on the edges.",
     "beats": [
        {"id": "b01",
         "text": "Stage three aligns the two halves. [[conv]]The version converter lifts the transformer to "
                 "operator set eighteen. Its IR version [[ir]]is set to match the tokenizer's. [[dom]]And the "
                 "contrib domain is copied across, so the transformer side knows it exists.",
         "visual": "At start: StageStrip chip 3 activates; two blocks fade in with badges 'IR 7 · opset 14' "
                   "(DOC) and 'IR 8 · contrib 1' (PROJ). At [[conv]]: transformer badge opset part becomes "
                   "'opset 18' (FadeOut/FadeIn). At [[ir]]: 'IR 7' becomes 'IR 8'. At [[dom]]: a small PROJ "
                   "chip 'ai.onnx.contrib' copies (moves a duplicate) from the tokenizer badge into the "
                   "transformer badge."},
        {"id": "b02",
         "text": "Stage four fixes a shape mismatch. [[mismatch]]The tokenizer emits a flat sequence. The "
                 "transformer wants a batch of one.",
         "visual": "Chip 4 activates; blocks slide apart. At [[mismatch]]: tokenizer output port label "
                   "'int64[seq]' vs transformer input port label 'int64[1, seq]'; a HOT dashed gap between them."},
        {"id": "b03",
         "text": "The trick is a rename. [[raw]]The tokenizer's output is renamed with a raw suffix. [[slice]]A "
                 "Slice node truncates it to five hundred and twelve tokens, the model's maximum length. Then "
                 "[[unsq]]an Unsqueeze writes the original name back, now shaped one by sequence length.",
         "visual": "Zoom: the gap becomes a node chain. At [[raw]]: edge chip 'input_ids' fades to "
                   "'input_ids_raw' (GRAPH). At [[slice]]: NodeBox 'Slice' (PROJ) with small param tag "
                   "'[0 : 512]', out chip 'input_ids_flat'. At [[unsq]]: NodeBox 'Unsqueeze' (PROJ) tag "
                   "'axes=[0]', out chip 'input_ids' (HILITE) with shape '[1, seq]'."},
        {"id": "b04",
         "text": "Downstream nodes still ask for input ids, and [[same]]they get it, already in the shape they "
                 "expect. No other node had to change. The same pair of nodes is added for the mask and the "
                 "token types.",
         "visual": "At [[same]]: the HILITE 'input_ids' chip connects to the transformer's input port, which "
                   "Indicates. On 'mask': two more Slice+Unsqueeze pairs appear stacked (attention_mask, "
                   "token_type_ids). Keep StageStrip; fade the rest at end."},
     ]},

    {"id": "S10_Merge", "title": "Stage 5: merge with prefixes",
     "design": "StageStrip chip 5. Hero: two graph silhouettes (tokenizer PROJ left, transformer DOC right) "
               "with tensor-name tags; prefixes 'pre_' and 'core_' stamp onto every tag; io_map wires as "
               "GRAPH arrows. Ends with a stacked bar of 820 nodes split 1 / 780 / 39.",
     "beats": [
        {"id": "b01",
         "text": "Stage five welds the graphs together with [[merge]]onnx dot compose dot merge models. Two graphs "
                 "can easily share tensor names, so every name gets [[prefix]]a prefix: pre for the tokenizer, "
                 "core for the transformer.",
         "visual": "At start: chip 5 activates; two silhouettes with tags: left 'text', 'input_ids', "
                   "'attention_mask', 'token_type_ids'; right 'input_ids', 'attention_mask', 'token_type_ids', "
                   "'last_hidden_state'. At [[merge]]: one-line CodeBlock 'compose.merge_models(pre, core, ...)' "
                   "at bottom. At [[prefix]]: 'pre_' (PROJ) and 'core_' (DOC) chips slide in before every tag "
                   "(rebuild each tag as new text with the prefix via FadeOut/FadeIn, no Transform)."},
        {"id": "b02",
         "text": "That prefix is why the model's input is called [[pretext]]pre text, and why Oracle's metadata "
                 "must use that exact name.",
         "visual": "At [[pretext]]: 'pre_text' tag Indicates (HILITE) and a small JSON CodeBlock "
                   "'{\"input\": {\"pre_text\": [\"DATA\"]}}' appears beside it with 'pre_text' highlighted; a "
                   "GRAPH line links the two."},
        {"id": "b03",
         "text": "An IO map [[wire]]wires each tokenizer output to the transformer input with the same name, "
                 "but only [[both]]names that exist on both sides. MPNet has no token type ids, so that wire is "
                 "simply skipped.",
         "visual": "At [[wire]]: three GRAPH arrows Create from pre_input_ids -> core_input_ids etc. At "
                   "[[both]]: Mono label 'io_map = names in both'. On 'MPNet': the token_type_ids wire turns "
                   "into a dashed HOT line and fades, caption 'MPNet: skipped'."},
        {"id": "b04",
         "text": "In the finished graph: [[nodes]]eight hundred and twenty nodes. One tokenizer node, seven "
                 "hundred and eighty transformer nodes, and [[added]]thirty-nine more with no prefix at all: "
                 "thirteen the pipeline writes by hand, and twenty-six small constants.",
         "visual": "Clear. At [[nodes]]: one long horizontal bar with DecimalNumber counting to 820. On 'One': "
                   "a 1-node PROJ sliver 'pre_ 1' (min visible width); on 'seven': a DOC block 'core_ 780'. At "
                   "[[added]]: a GRAPH block '39' splitting into 'pipeline 13' (PROJ) and 'Constant 26' (MUTED). "
                   "Keep StageStrip; fade the rest."},
     ]},

    {"id": "S11_PoolNormalize", "title": "Stage 6: pool, normalize, squeeze",
     "design": "StageStrip chip 6. Hero: the tail of the graph as a vertical or horizontal chain of PROJ "
               "NodeBoxes: ReduceMean -> Pow -> ReduceSum -> Sqrt -> Max -> Div -> Squeeze, each with its "
               "output tensor name in Mono (pooled, squared, sum_sq, l2_norm, l2_safe, emb_2d, embedding). "
               "A CLS branch (Gather + Squeeze) appears as an alternative path above the ReduceMean. Ends with "
               "the full GraphChain (same as S01/S07) and the serialized byte counter.",
     "beats": [
        {"id": "b01",
         "text": "Stage six finishes the job. [[clear]]The transformer's old outputs are cleared. For mean "
                 "pooling, [[mean]]one ReduceMean node averages the last hidden state over axis one.",
         "visual": "At start: chip 6 activates; DOC block 'core' with output tag 'core_last_hidden_state'. At "
                   "[[clear]]: its graph.output marker (HILITE ring) is crossed out (HOT) and removed. At "
                   "[[mean]]: NodeBox 'ReduceMean' (PROJ) attaches, tag 'axes=[1]', out 'pooled  [1, 384]'."},
        {"id": "b02",
         "text": "Models trained with CLS pooling, like BGE small, take [[gather]]a Gather at index zero on the "
                 "token axis, then a Squeeze. Just the first token's vector.",
         "visual": "At [[gather]]: an alternative branch above: NodeBox 'Gather' tag 'axis=1, [0]' -> 'Squeeze' "
                   "(PROJ, dimmer), label 'cls  (bge-small-en-v1.5)'. A small 6-row grid shows row 0 lifting "
                   "out. Then the branch dims to 0.3."},
        {"id": "b03",
         "text": "Normalization is [[five]]five nodes. Pow squares every element. ReduceSum adds them up. Sqrt "
                 "takes the root. [[max]]Max puts a floor of ten to the minus twelve under it, so an all-zero "
                 "vector can never divide by zero. [[div]]Div does the rest.",
         "visual": "At [[five]]: five NodeBoxes lay out after ReduceMean; each lights as named (b.at_word "
                   "'Pow', 'ReduceSum', 'Sqrt'); out tags 'squared', 'sum_sq', 'l2_norm'. At [[max]]: 'Max' "
                   "lights with tag Tx '\\epsilon = 10^{-12}', out 'l2_safe'. At [[div]]: 'Div' lights, out "
                   "'emb_2d'; a GRAPH arc shows Div's second input coming back from 'pooled'."},
        {"id": "b04",
         "text": "A last Squeeze drops the batch axis, and the output is named [[emb]]embedding: float "
                 "thirty-two, three hundred and eighty-four. Any leftover batch size dimension is pinned to "
                 "one. Then [[ser]]the whole graph is serialized: ninety point seven million bytes.",
         "visual": "At [[emb]]: NodeBox 'Squeeze' -> output port 'embedding  float32[384]' (PROJ, HILITE ring). "
                   "On 'pinned': small chip 'batch_size -> 1'. At [[ser]]: the tail collapses into the full "
                   "GraphChain (same build as S01), which then shrinks into a file icon "
                   "'ALL_MINILM_L6_V2.onnx' with counter to '90,714,721 bytes'. Fade everything incl. "
                   "StageStrip at end."},
     ]},

    # ------------------------------------------------------------------ Part 4: Oracle
    {"id": "S12_Load", "title": "Loading the bytes into Oracle",
     "design": "Open with play_chapter_card(self, 'Part 4', 'Into Oracle'). Hero: the file icon from S11 "
               "flying as a ROW stream of bytes into oracle_db() (large, right side); a PL/SQL CodeBlock on "
               "the left; the metadata JSON as a CodeBlock (lang json, valid JSON). Preflight as a vertical "
               "list of seven drawn PROJ check marks.",
     "beats": [
        {"id": "b01",
         "text": "Getting those bytes into Oracle takes [[call]]one PL SQL call: DBMS_VECTOR dot LOAD_ONNX_MODEL. "
                 "The bytes travel [[bind]]as a bind variable. No file is staged on the database server.",
         "visual": "At start: file icon left, oracle_db() right. At [[call]]: CodeBlock (sql) lines 'BEGIN' / "
                   "'  DBMS_VECTOR.LOAD_ONNX_MODEL(' / '    model_name => :model_name,' / "
                   "'    model_data => :model_data,' / '    metadata   => JSON(:metadata));' / 'END;'. At "
                   "[[bind]]: ':model_data' highlighted; a stream of small ROW squares flows from the file icon "
                   "into the cylinder; a crossed-out folder icon (HOT) on 'staged'."},
        {"id": "b02",
         "text": "The metadata tells Oracle how to read the graph: [[func]]function embedding, [[out]]the output "
                 "named embedding, and [[in]]the input pre text, fed from the data argument.",
         "visual": "CodeBlock (json): '{' / '  \"function\": \"embedding\",' / '  \"embeddingOutput\": "
                   "\"embedding\",' / '  \"input\": {\"pre_text\": [\"DATA\"]}' / '}'. Highlight line 1 at "
                   "[[func]], line 2 at [[out]], line 3 at [[in]]; at [[in]] a mini GraphChain end labels "
                   "('pre_text' and 'embedding') link to the JSON lines with GRAPH arrows."},
        {"id": "b03",
         "text": "Loading is idempotent. The loader first checks [[catalog]]user mining models. If the name exists "
                 "it does nothing, unless you pass [[force]]force, which drops the old model first.",
         "visual": "At [[catalog]]: RowTable(['model_name', 'mining_function'], [['ALL_MINILM_L6_V2', "
                   "'EMBEDDING']]) titled 'user_mining_models'. On 'nothing': chip 'exists -> skip' (MUTED). At "
                   "[[force]]: Chip '--force' (HOT) -> 'DROP_ONNX_MODEL' -> 'LOAD_ONNX_MODEL' sequence."},
        {"id": "b04",
         "text": "Before any of that, preflight runs [[seven]]seven checks: the connection, the database version, "
                 "the vector package, the embedding function, two privileges, and the model catalog. In the "
                 "recorded run, all seven passed in [[ms]]two hundred and thirty-four milliseconds.",
         "visual": "Clear. At [[seven]]: a vertical list of seven Mono rows ('connect', 'database version', "
                   "'DBMS_VECTOR package', 'VECTOR_EMBEDDING function', 'CREATE MINING MODEL privilege', "
                   "'EXECUTE on DBMS_VECTOR', 'mining model catalog'), each getting a drawn PROJ tick as named "
                   "(b.at_word). At [[ms]]: counter to '234 ms'. Fade to black."},
     ]},

    {"id": "S13_QueryVerify", "title": "Query, guard, verify",
     "design": "Hero: the S00 SQL CodeBlock returns (same lines), now dissected: the bind (:text, ROW) vs the "
               "bare model token (HOT then PROJ once validated). The regex as a Mono railroad: [A-Z_] then "
               "[A-Z0-9_]{0,127}. Verify: three check rows with values; a 2-D cosine sketch with three unit "
               "arrows king, queen, banana (illustrative angles from the measured cosines).",
     "beats": [
        {"id": "b01",
         "text": "Now the model is a SQL function. [[query]]VECTOR_EMBEDDING, model name, using your text as data. "
                 "Your text is a bind variable. [[token]]The model name is not. Oracle needs it as a bare SQL "
                 "token.",
         "visual": "At [[query]]: CodeBlock 'SELECT VECTOR_EMBEDDING(' / '  ALL_MINILM_L6_V2' / '  USING :text AS "
                   "DATA' / ') FROM dual;'. On 'bind': ':text' highlighted ROW with tag 'bind'. At [[token]]: "
                   "'ALL_MINILM_L6_V2' highlighted HOT with tag 'SQL token'."},
        {"id": "b02",
         "text": "A bare token is an injection risk, so every path that writes a model name into SQL goes "
                 "through [[regex]]one whitelist: an uppercase letter or underscore, then up to a hundred and "
                 "twenty-seven letters, digits or underscores. [[reject]]Anything else is rejected before a "
                 "cursor opens.",
         "visual": "At [[regex]]: Mono '^[A-Z_][A-Z0-9_]{0,127}$' large; segments underline as described. "
                   "'ALL_MINILM_L6_V2' passes (PROJ tick, the token highlight turns PROJ). At [[reject]]: a "
                   "string 'X; DROP TABLE t--' slides toward it and bounces off with a HOT Stamp 'ValueError'."},
        {"id": "b03",
         "text": "Verify then asks three questions. [[dims]]Are there three hundred and eighty-four dimensions? "
                 "[[norm]]Is the length one? In the recorded integration run against Oracle, it was off by less "
                 "than one part in ten million.",
         "visual": "Clear. Three rows build. At [[dims]]: 'dims' -> '384' PROJ tick. At [[norm]]: 'norm' -> "
                   "DecimalNumber to '1.000000058' (ValueTracker), PROJ tick; caption 'Oracle integration run' "
                   "(MUTED)."},
        {"id": "b04",
         "text": "And [[sim]]is king closer to queen than to banana? Running the same graph locally in "
                 "onnxruntime gives [[kq]]zero point six eight for king and queen, and [[kb]]zero point four "
                 "for king and banana.",
         "visual": "At [[sim]]: third row 'king·queen > king·banana' and a unit circle sketch with arrow 'king' "
                   "(ROW). At [[kq]]: arrow 'queen' at angle arccos(0.6807) with Tx 'cos = 0.68' (PROJ). At "
                   "[[kb]]: arrow 'banana' at angle arccos(0.3950) with 'cos = 0.40' (MUTED); PROJ tick on row "
                   "3; caption 'local onnxruntime run'. Fade to black."},
     ]},

    {"id": "S14_Reranker", "title": "Rerankers: two strings, one score",
     "design": "Hero: a token strip showing the pair splice: q row '[CLS] q... [SEP]' (PROJ) and d row "
               "'[CLS] d... [SEP]' (ROW); the d row's [CLS] drops out and the rows concatenate; a segment-id "
               "row 0 0 0 0 1 1 1 below. Ends with a score number line from -12 to +10 with three dots for "
               "the Berlin documents.",
     "beats": [
        {"id": "b01",
         "text": "The same machinery loads cross-encoder rerankers. A reranker reads [[pair]]a query and a "
                 "document together, and returns one relevance score.",
         "visual": "At start: NodeBox 'cross-encoder' (DOC) center. At [[pair]]: two Mono strings flow in: "
                   "query 'How many people live in Berlin?' (PROJ) and doc 'Berlin has a population of 3.7 "
                   "million inhabitants.' (ROW); a single output 'score' appears on 'score'."},
        {"id": "b02",
         "text": "So the pipeline builds [[two]]two tokenizers, prefixed q and d. Each one wraps its text as CLS, "
                 "text, SEP. The splice [[drop]]drops the document's leading CLS and [[concat]]concatenates, "
                 "giving the pair format the model was trained on.",
         "visual": "At [[two]]: two BertTokenizer NodeBoxes labelled 'q_' and 'd_'. On 'wraps': token rows "
                   "'[CLS] q1 q2 q3 [SEP]' and '[CLS] d1 d2 [SEP]' (illustrative lengths). At [[drop]]: d's [CLS] "
                   "cell turns HOT and fades. At [[concat]]: rows slide into one: '[CLS] q1 q2 q3 [SEP] d1 d2 "
                   "[SEP]'."},
        {"id": "b03",
         "text": "Token type ids are built from the two lengths: [[zeros]]zeros over the query, ones over the "
                 "document. The model is registered as [[regression]]a regression model, and called through "
                 "PREDICTION.",
         "visual": "At [[zeros]]: a row under the tokens: '0 0 0 0 0' (PROJ) then '1 1 1' (ROW) on 'ones'. At "
                   "[[regression]]: JSON CodeBlock '{\"function\": \"regression\", \"regressionOutput\": "
                   "\"logits\"}' then Mono 'PREDICTION(model USING :q AS DATA1, :d AS DATA2)'."},
        {"id": "b04",
         "text": "Ask how many people live in Berlin. The population sentence scores [[high]]eight point seven "
                 "nine. The Brandenburg Gate sentence, about Berlin but not the answer, [[mid]]minus six point "
                 "eight five. Bananas: [[low]]minus eleven point one five.",
         "visual": "Clear. Number line from -12 to 10 (FAINT axis, ticks every 4). At start: query caption at "
                   "top. At [[high]]: PROJ dot at 8.79 with short label 'population  8.79'. At [[mid]]: MUTED "
                   "dot at -6.85 'Brandenburg Gate  -6.85'. At [[low]]: HOT dot at -11.15 'bananas  -11.15'. "
                   "Labels alternate above/below so they don't collide. Fade to black."},
     ]},

    {"id": "S15_Limits", "title": "Limits",
     "design": "Calm, list-like. Left: two tokenizer families as cards: 'WordPiece' (PROJ, supported) vs "
               "'SentencePiece' (HOT, NotImplementedError). Then the seven preset chips in two groups. Ends "
               "with a one-round-trip-per-document diagram.",
     "beats": [
        {"id": "b01",
         "text": "There are limits, and the tool states them. The tokenizer operator is [[wordpiece]]word piece "
                 "BERT. Models built on [[sp]]SentencePiece, like XLM-RoBERTa or multilingual E5, have no "
                 "[[unk]]bracket UNK token, and the build stops with a clear not implemented error.",
         "visual": "At start: header 'Limits' (SectionHeader ok). At [[wordpiece]]: card 'WordPiece' (PROJ) with "
                   "Mono '[UNK]  [CLS]  ##ing'. At [[sp]]: card 'SentencePiece' (HOT) with Mono '<unk>  ▁the' "
                   "(if the ▁ glyph is missing use '_the'); names 'XLM-R', 'multilingual-e5' under it. At "
                   "[[unk]]: '[UNK]' Indicates; HOT Stamp 'NotImplementedError' on the SentencePiece card."},
        {"id": "b02",
         "text": "Seven curated presets are tested: [[emb]]five embedding models, from three hundred and "
                 "eighty-four to seven hundred and sixty-eight dimensions, and [[rr]]two MS MARCO rerankers. Any "
                 "other word piece sentence transformer works through [[hf]]the from Hugging Face flag.",
         "visual": "Clear. At [[emb]]: five PROJ chips 'all-MiniLM-L6-v2  384', 'all-MiniLM-L12-v2  384', "
                   "'all-mpnet-base-v2  768', 'bge-small-en-v1.5  384', 'nomic-embed-text-v1  768'. At [[rr]]: "
                   "two ROW chips 'ms-marco-MiniLM-L-6-v2', 'ms-marco-MiniLM-L-12-v2'. At [[hf]]: Terminal "
                   "line '$ onnx2oracle load --from-huggingface BAAI/bge-base-en-v1.5 \\' / '  --pooling cls "
                   "--normalize --dims 768 --name BGE_BASE_EN_V1_5' (recolour continuation to INK)."},
        {"id": "b03",
         "text": "And the rerank command scores [[trip]]one document per round trip. That is fine for re-ranking "
                 "a top-K list, not for scoring a million rows at once.",
         "visual": "Clear. At [[trip]]: client icon (ConsumerIcon 'app') and oracle_db(); three request/response "
                   "arrow pairs animate one after another, each labelled 'PREDICTION(q, d_i)'. On 'top-K': chip "
                   "'K up to 100' (PROJ). Fade to black."},
     ]},

    # ------------------------------------------------------------------ close
    {"id": "S16_Close", "title": "Close",
     "design": "Three creed lines revealed one per mark, centered, SERIF italic HILITE for the key phrase of "
               "each. Then end card: 'onnx2oracle' in Mono (PROJ), run commands in a Terminal, MUTED credits "
               "'Animation: Manim Community Edition · Narration: Kokoro-82M, open-weight TTS'. Hold about 3 s, "
               "fade to black.",
     "beats": [
        {"id": "b01",
         "text": "So, what is an ONNX file? [[c1]]A protocol buffer of named tensors and named nodes. [[c2]]Weights "
                 "are raw little-endian bytes. Edges are just matching strings.",
         "visual": "At start: GraphChain() faint (opacity 0.3) in the background, fading during the sentence. At "
                   "[[c1]]: line 1 'A protocol buffer of named tensors and nodes.' At [[c2]]: line 2 'Weights "
                   "are bytes. Edges are names.'"},
        {"id": "b02",
         "text": "And what does onnx2oracle add? [[c3]]It grafts the tokenizer and the pooling onto the "
                 "transformer, so one graph goes all the way from string to unit vector.",
         "visual": "At [[c3]]: line 3 'One graph: string in, unit vector out.' (HILITE italic). GraphChain "
                   "pulses once PROJ end to end (ShowPassingFlash along the chain)."},
        {"id": "b03",
         "text": "[[cmd]]pip install onnx2oracle, load a preset, and call VECTOR_EMBEDDING from SQL. The data "
                 "never leaves the database.",
         "visual": "At [[cmd]]: creed fades; end card: Mono 'onnx2oracle' (PROJ, HEADING) top; Terminal "
                   "'$ pip install onnx2oracle' / '$ onnx2oracle docker up --wait' / '$ onnx2oracle load "
                   "all-MiniLM-L6-v2 --target local' / '$ onnx2oracle verify --target local'; MUTED credits "
                   "below. After the beat: self.silence(3.0) holding the card, then fade to black."},
     ]},
]
