# Re-record with: ORACLE_DSN=user/password@host:port/service vhs docs/demo.tape
# The user needs CREATE MINING MODEL and a table ARTICLES (body VARCHAR2(200), embedding VECTOR(384, FLOAT32)) with some
# rows. search.sql, in the working directory, is the query. ALL_MINILM_L6_V2 is replaced if it exists.
Output docs/images/demo.gif

Set Shell bash
Set FontFamily "DejaVu Sans Mono"
Set FontSize 18
Set LineHeight 1.35
Set Width 1280
Set Height 620
Set Padding 32
Set TypingSpeed 35ms
Set Framerate 20
Set Theme { "background": "#121214", "foreground": "#f3f2ee", "cursor": "#f3f2ee", "selection": "#3a3a40", "black": "#121214", "red": "#ff5b40", "green": "#7ddb9c", "yellow": "#ffd166", "blue": "#4b86ff", "magenta": "#ff8068", "cyan": "#8fb2ff", "white": "#f3f2ee", "brightBlack": "#a3a29e", "brightRed": "#ff8068", "brightGreen": "#8fb2ff", "brightYellow": "#ffd166", "brightBlue": "#8fb2ff", "brightMagenta": "#ff8068", "brightCyan": "#8fb2ff", "brightWhite": "#ffffff" }

Hide
Type "export PS1='$ ' HF_HUB_OFFLINE=1; onnx2oracle drop ALL_MINILM_L6_V2; export ONNX2ORACLE_CACHE=$(mktemp -d); clear"
Enter
Sleep 3s
Wait+Screen@60s /^\$\s*$/
Sleep 1s
Show

Type "onnx2oracle load all-MiniLM-L6-v2"
Enter
Wait+Screen@180s /FROM dual/
Sleep 2s

Type "onnx2oracle verify"
Enter
Wait+Screen@180s /worst cosine/
Sleep 2500ms

Type "clear"
Enter
Type "cat search.sql"
Enter
Sleep 2s
Type "sqlplus -s $ORACLE_DSN @search.sql"
Enter
Wait+Screen@60s /million/
Sleep 5s
