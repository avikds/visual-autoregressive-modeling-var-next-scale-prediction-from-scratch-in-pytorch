# Visual Autoregressive Modeling (VAR): Next-Scale Prediction from Scratch in PyTorch

Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction (Tian, Jiang, Yuan, Peng and Wang, 2024), rebuilt in PyTorch on one CPU. VAR stops generating an image one token at a time in raster order and instead generates a whole token map per step, coarse to fine. Build the multi-scale residual VQ tokenizer first: one shared codebook, the encoding and reconstruction loops with the extra convolutions phi_k, and the autoencoder that trains it on 16 x 16 handwritten digits. Then the VAR transformer: the block-wise causal mask, the inputs each scale sees, attention with normalised queries and keys, blocks with adaptive layer norm driven by the class, the start token, and the next-scale loss. Finish with generation: scale-by-scale top-k sampling, zero-shot in-painting by teacher forcing, and a raster-scan next-token baseline on the very same tokens. The final script trains the tokenizer, VAR and the raster baseline, compares their losses, model calls and sampling time, fills in masked digits, and fits a power law over a small ladder of depths, printing the paper's numbers next to ours and saying plainly where a CPU-sized run differs.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** resize_map
- [x] **2.** quantize
- [x] **3.** msvq_encode
- [x] **4.** msvq_decode
- [x] **5.** MultiScaleVQVAE
- [x] **6.** block_causal_mask
- [x] **7.** scale_inputs
- [x] **8.** QKNormAttention
- [x] **9.** AdaLNBlock
- [x] **10.** VARTransformer
- [x] **11.** next_scale_loss
- [x] **12.** var_generate
- [x] **13.** edit_masks
- [x] **14.** raster_generate

## Results

```
Data: 6,000 MNIST training digits and 1,000 test digits, shrunk to 16 x 16.
Judge (logistic regression on real pixels, not part of the paper): 92.0% of real test digits read as their own class. It reads generated digits below.

[1] Multi-scale residual VQ tokenizer: scales (1, 2, 4, 8), one shared codebook of V = 128, 400 steps of 64   [6s]
    42,993 parameters, of which the 4 convolutions phi_k: 9,280
    tokens per image: 1 + 4 + 16 + 64 = 85; codes used on the training set: 105 of 128
    reconstruction identity: max |f_hat + final residual - f| = 3.6e-07
    decoding the first 1 map  (up to 1 x 1): pixel MSE 0.2970, judge reads the true class  12.9%
    decoding the first 2 maps (up to 2 x 2): pixel MSE 0.2800, judge reads the true class  12.9%
    decoding the first 3 maps (up to 4 x 4): pixel MSE 0.2008, judge reads the true class  39.5%
    decoding the first 4 maps (up to 8 x 8): pixel MSE 0.0336, judge reads the true class  88.5%
    The paper's tokenizer: V = 4096 shared by all scales, 16x downsampling, 10 scales for 256 x 256 images,
    perceptual and GAN losses on top of the two squared errors used here.

[2] VAR (next-scale) and a raster-scan baseline (next-token) on the same tokens: depth 2, width 64, 2 heads, 600 steps of 32   [18s]
    main parameter count 18 d w^2 = 147,456 each; 173,252 with embeddings and head; trained in 28s and 29s
             test CE avg  last map calls/img  attn cost  top-8: time, judge  top-19: time, judge
    VAR            0.984     1.046         4      7,692    0.26s  78.5%      0.24s  79.0%
    raster         0.842     0.876        85    208,335    5.14s  83.0%      5.19s  74.0%
    judge on the tokenizer's own reconstructions of test digits: 88.5% (the ceiling for any model on these tokens)
    sampling 200 images: raster takes 19x as long as VAR
    attn cost = sum over model calls of (tokens in the sequence)^2, the count the paper's complexity proof uses
    (no KV cache). Paper, 256 x 256: VQGAN raster 256 steps, relative time 19; VAR-d16 10 steps, time 0.4.
    Paper FID: VQGAN (raster AR, 1.4B) 15.78; AR baseline of the ablation (227M) 18.65; AR to VAR (VAR-d16 without AdaLN, 207M) 5.22; VAR-d16 (310M) 3.3; VAR-d30 (2.0B) 1.92; DiT-XL/2 (675M) 2.27
    Read: both models see the same 85 tokens. Next-token prediction conditions every token on all earlier ones,
    so on these tokens it reaches the lower cross-entropy; VAR predicts the 64 tokens of the last map at once,
    independently given the coarser maps, and pays for that in loss. It needs 4 model calls instead of 85.

    VAR, top-8, classes 0 to 9:
    .              .  .              .  .              .  .             ..  .                 .              .  .             ..  .              .  ..            ..  .              .
                                                                     ..                                                   ..
                                                                  ..--.                                                 .++:                                 .:.
                              ::.             .:   ..            :+#*-             .                                    +%=           .                   ..:=#+.
          .-**+-             .**.            .-#+::=:           -#@#-              .. .           .=*#=::.             :+.           .-: ....           .=++%%#%+.         =*=::-.
          +@@##*:            .@=               =+=#%.          .+*+*:             .:.:*:          :+*%%##:            :=-           .:*+-=%@*:          -=.-@*=@%:        -@@*=+#:
        .=@@: :@+.           :%:              .=##@%           :+==*:            .+*+*%:           .:+-=#:           =**-:           .=####%-           ...+%#%@+.        =#:.-*%.
        =@%-. -@*.           =@:             .+**=+*.          :*%%*:            -%*-*#             =#::+.          :+=+-:           .=+=:.+:            :*%#*#=         .=#:.-@#.
        =+.   =%.            -@:            .+*--:+*.           =@@=.            =#=-##             =@+--           .:=#=---          .   .*:            -%@+-.           -%*=+@=
       .+-    +#             -%.            -#:.=*@+.          .-===:           .:=++%*.            -#+-.            :%%--*#.             =*             -#@#:            :++=+@:
       :#+. .-#%.            *%.           .#@==*@#.         .-:. :-:              -+#+              ::=-            -%%**@%.           .-@+             :+#*.                +%.
       .*%+*%%#-            :#*..          :#@*=+*-          .+#=--:.              :+#*.          .:--+%*.          .:+##*+-            :+*:            .+*+:                 *#.
        :+*++:.             .--.            .:...:.           -###=.              .+##*:          :+%@@@=.            .:.                :=.            -#+:.               .+@@=.
        ...                  ..                                                   :+-::.           :=-:.                                 .=:.           :=.                 :+=*+:
                      .                 .                 .                 .     ..          .    . .          .                 .       :.            ..            .     ...::.
    .                 .                 .                 .                 .                 .                 .                 .                 .                 .       ....   .

    raster baseline, top-8, classes 0 to 9:
    .              .  .              .  .     .....       ..             .  .              .  .              .  .             ..  .              .  .                 .              .
                   .                           ...                                                                       ..
                              ..               :-:               ...                                                     =+.                                  :.
                              ==.             .=#*:            .=##+.              :   .                                :@#.                                .=*=
           .-:..             .#%.             :+%@*:        .=*%@@@@:             =#:.:=:           ..::....            =#-          .:..::::             .=###*.          :===:..
          .+@#*+.             +@:             :--+%=        :++-:.+@:            :@*..%+           .:=%@%#*-.          -#-          .=%@@@@@#.           .=@#:-*.         -@@%%@%-
         .+%+:=#:             *%:             .. :#-         .    =#:            *@-:+@:           .=*#*+=+:          .**:            -*#+=%%.            =@+:+*.         -%:  +%:
        .*@=  -#:           .-@*.                +*.             :#+.           :@@=+@@:           +%*:.  ..          =*=-            .:.  +%.           .*%++*:          =*:.:*%.
        :*:   +%           .:%@:             .::+%-             :*@=:::.        :@%+*%=..          +#+-.             +@=-++.          ..  .%#.          .=%%#%-           -###%@%:
        :*..::*%           .-@#..           :--=%*           ...-+++*%%-.       :++*%*..          :-:=*:            :@@:.-#=              =@-           -%%*#%.           :**==##:
        -*-:: =%.          .=@-            .++=+#-           -*-...=%%=.         .-##:           :*-:*%:             +#-.:+:            .-%#:           -@#==#+           ..  .*+
        :-::..+=           .*@.            :#@%#+:.          :+-..=%%-            .:..           :+**#=.             =@#+*=             :#@=.           =%#==##:              :%-
         .-+:.:.           .+*.            .+#=....            .:=%@-                .--.          -=.               :=-=-.             :%#-            :+#%%@#:              :+:
         .--                ..             .:.                   .-:                 .==           .                 .                  -+=:            .:-=--:.              ...
    .                 .                                   .                 .         .       .                 .                 .     ....        .                 .
    .                 .                 .                 .                 .                 .                 .                 .                 .              .  .

[3] Zero-shot in-painting and out-painting by teacher forcing (no class label), and class-conditional editing   [88s]
    no teacher forcing (an unconditional sample): judge agrees with the test digit's class  13.0%
    in-paint the top half from the bottom half: 50.6% of tokens generated; judge reads the original class  50.0%
    in-paint the centre 8 x 8 box: 29.4% of tokens generated; judge reads the original class  21.0%
    out-paint everything outside the centre box: 76.5% of tokens generated; judge reads the original class  82.0%
    edit: centre box regenerated as class (y + 1) mod 10: 29.4% of tokens generated; judge reads the original class   7.5%, the requested class  67.5%

    Top row: test digits. Then: top half in-painted, centre in-painted, out-painted, centre edited to y + 1.


                                %
            :-                 ==                .=#=                                               =%@*=                +=:                              :*.                    .#.
          -#@@+.              .#                +@@@%             =@=             :=*%.            .%@@@@%:            *%**%=            -#@@-            :@*                 .  +*
         .@@+-#+              *-               :%@@@*            +%--            +%=-#-            #@@*%@@=          .#@-  *@.          =%-.              .@%                *# :@:
         .@# .#+             :*                .-.#@:           =%:-*            .   %:           -@@+ .*@%          #%=   .@-         .%:  :-             #@               +@#.#=
         .@%%@*              #:              -+*:.@#            %::%+               -%            #@%.  *@%         +@*    .@-         =#  :%=             +@:             -@*.+#
          *@%@-             -%*#-           +@#%@%%.            ##@%.               *+           =@@-   *@=        -@*    .*#.         #-.=@*              :@=            -@+ =@#
         :@#.+#             #: :#          =@+ .@@-             :+@:               .%.           @@@.  +@@=        -%.   :%%.          ##@#%.              .@%.          .%#+*@#.
         =%  +#            .@.+*.          @+ :#%@-              +#                =#            @@@***@@+         -%: .*@*            :-.*+                %@.          .***@=
         =# -%=             %#-            %#%@# #%:             %-                #-            =%@@@@@%:         -%@@@%:               :%:                *@.            .%+
         -@%@*                             :*=:   .:            .%.               :%              :=%@%=            .==-                 %=                 -#.            =#
          :=:                                                   =*                -*                                                    *#



    .              .  .              .  .                 .                 .              .  .                 .              .  .              .  .              .  .
                                                                   ..                                    .
            ..                :.                  ..              --.                                   .-.                                                                        .
            ::              .=#-                .:=-             :#-                 ...                ==                   .         .:.               .                       .--.
           .=+=.        .-:-*%=             .-++:...             -#:              .+#%*-:.        .-**##%*:          :=++***:          :*++*=.           :-:=*+:            :+++++=.
        .=-=+@@-        :=::*#: ..          -#@#   .            .+#-.            .*%**--=:        =@@++@@%*-.       .=#@%##%:          =+-+%*.           =*+*%%*.           =@@%@+
        -@#==%*          :.-#@=:...         :*#=   .            -=:--.           :*+-=:.:        .*@- :#**@*:        :##-:+%          :#: .=-            :-:-+#*.           *%+*%-
        -+==*@-          .::+@*=:           =@*-  ..           .**-*#:           :+*#%:.         :%%:.-+:=%-        :*%=. +%          -%. .+=.           ..:*%#-           -@*-*#.
        .:*@@@*             =#**+.         .@@+==+=.           .*%@%-              .*#.         .+@#   :-*+        .**:.  =@-.        -@+-+@+.             -%#.           :%%==#*.
         :@%-+*.           .**-##.         =@=.-#@=             .+%-                %+         .-@@=   :##.        =#.   :%@=:        -%#*%%:.             :#*.          .+@#*##=.
         =@-.=*.           -%*+#-         :%%-=*%@#:            .#*                =@:          :*@=. :*@-         =#:.-#@#:.         .::-#=.              .+#.          .-*#%=
         =@=:**.          .-##*=         .-%@%@*-+#=.           -@-               .%*           .-%@@%@@*.         -#%%@%=.              =#:.              .*@-           .-%*
         =%@%%:               .           .-==:  .-.            =%.               -%-          ...:+@%+-.           -+*-   .            :#=                .=*-            :*-
         .-+=:                                   .              -+.               -+.              ..                ..                .=+                  ..             .:
    .      ..         .                 .                       ..          .     ..          .                 .                       ..          .                 .
    .                 .                 .                 .                 .                 .                 .                 .                 .                 .

    .              .  .             ..  .              .  .              .  .              .  .              .  .                 .              .  .              .  .
                               ..
             .                 =+.                 .                                                 ....                 ..                              ..                      ..
            :-                +#=               :-=-.             :                  ..             :*++:.              .=*=            ...               =:                     .+-
           .=+-.           .=#+:.             .=+:.::         .---+:            .=**##-.            -#%@*:.          .-+%@@@*:          .-+*+:           .*==*+:            .=+**%@-
        .---+@%-           -@*  .            .=@-  .=.        :+=+#-.           -%%#**:            .#+-%#-.         .-#@%++@@-         :--+%#:           =*=*%%+.           =@%%#+-.
        :%*==@*.          .#@- ..            .#%-.:=-          ::--:.            --.-+:            *@--%%+-.         :@%==*%%:        .*=..-:           .#- :+#*.           +#==:
        :#*=+%-          .-**+-...          .=%#=--:           .:. ..            -#+*%-           =%%*%@+==:        .=%+-=%@*:        -*:.::.           -*  -%%=           -@#++:
        .=#%@@=             -%#+=-         .-*#+-:.             .. .:            =%++%:          =%#*@@=  .        .:...:+*==:        .:.:-=*+:         -*-:*@%-          -*+-=%+
         :#@@@*.            -#%@%-         -=-=+*-                 --.           :-:=#.         :#*--##.           :.  :#@=.:.           ..-#=          -+=+###=         .=-..+@+.
         -%#**-             :=*#+         :#+-=#%=                :-:             ..**          .-:.:+-            :===*@#.               .--            .-*#*#*:         ...=@%:
         =@#=*:            .:==-.         -%%#*-.:.             .=*=..             :@=           .:-*#:.           :+%%#=.              .-+=..            -+#%%=.           +%*:
         =%%%#.             ...            -==:  ..             -%+..             .*#             .=@#-.            :++-.               -%+..             ..-+=.           .*=
         :=++-                                   .              -+                :+.              ... .            ...                 ==                  ...            .:
    .      ..         .                                         ..          .     ..          .                                   .     ..          .                 .
    .                 .                 .                 .                 .                 .                 .                 .                 .                 .

    .              .  .              .  .             ..  .                 .              .  .              .  .                 .              .  .              .  .

           .                .. ..                  ..             ..                                                      ..              ..                :.                    ..
           :...            .--:-.                 :=-             ==                  ..                                :+#=.             -=             ..=#:                    =:.
          -##%%=              :*.              .+%%%:            -#%-.            :=*#=.:.        .=**#%#-            :*@%%*.           .+@@*-           .-%@:               ....==
         .%#:-*+              *=               -#*+*.           :*%%=.          .=#**@-:=:        -%@#**#+.          .#%- :=.          :#@*=+=.          .:%%:             .-#=-=#.
         =@+::++.            +%.              :-:.=@+.          =*=*+.           .. :%:.+:        :#=.  =#.          *@-  .-.          :*:  =*.          .:*%-             .#@*=**.
         -#%#%%=            .%%-             =%+:-%@+.         .##+#=.              *@: -:        =@-   +%.         -@#.   -.          =+ .-@#.          ..=%=             =@*==%=
         .+@@@%.            =%*%+.          :##**#*:           .*#%#:               %#  .         *#    *#          -+.   -+.         .%#==%%-             :#*.           .#*-=#@:
         :%*:=#.           .#+:##.          == :#@=             .*@=               .@=           :%=   .@+         .-.   :@*         .-%#*%%=..            .*#.           +@*+##=.
         +@-.=#.           -%=-#-          .=-:+@@#-            :#*.               =@:           :#-  :*@-         .-:.:+##:          .::=*+:.             .+*.          .*%%@=
         =@+-**.           =@###.          .+#%%=:=-           .-*.               -%*..          .*%%@@%*:.         =*#@%*: .          :==+=:             ..+#:          .:-**
         :%@%%:           :*@%@#.           :+-.   .            ..               :#@-             =#@#=..            -*+:..            -+---.              .=%=.            ::
         .-=-:            :=-:=-             .                                   -+-                                  :                ..                   :=-.
    .                         .         .                 .                 .     .                             .                 .                 .                 .
    .                 .                 .                 .                 .                 .                 .                 .                 .                 .

                   .  .             ..  .              .  .              .                    .              .  .                 .              .  .              .
                               ..
             .                .==.                ..                                                 ....                .:.                              ..                      ..
            ::                :#+               .:+=.             ..                 ..             :*+=:.              .=*=             .:              .*=   .                 .*-
           :++-:           .:-+#-           .=*#*#%*-.           :===:            .-**-.            -*#%*-.             :*#@+.           -+:             :@@##*+:           .=++*#@-
         .+**%@+.          :#@@%=.          -**#**=.:.         .:=::+=.          .*@@+::.          .+++%#+:             +*+%@-          =#%*-.           .--+#%#.           =@@@*+-.
        .*#:.-=.           :%@+*+.            :+*#:            .+-  =*.         .*@@#--=:         .*@@%%+==.           =@##@@-        .+%**#*=.             :+#*.          .*#==:
        -@#-.::.           :*+.=*:         ...-##*.            -%=. =%.         -+=#@*=:          +#%@@*..=:         .-%@*++*:        -%=.. .=.            .=%@=          .=%+::.
        -*%%@%#+:.         :+#**=          .:.=#*#:           .+=.. =*.           .+#=:          ==..=*.  :        ...:*#- .-.        -+-.  :+.           .:+@#-          .-*+=-
        ..:-+@%=          ..=@@=           -. =*+*:           :+.   +-            .==-.         :*.  ++            :.  -%=..:.        .==: .*+          .--+##*=          .-++**.
             ==             =@+.          :*--+=-+:           :-..:==.           .-+*=:         .-  .#-            :.  +@*. .          -++==+:          :#@@%##*:        .:=--**.
         .  :*-           .:+*.           -%@%%+-=-           ..:+%*:.          .:=%*:          ....*@-.          ...:*%#:              -%#=:.          =*++*%%=         .-*#**=.
         -*#@%:             :.             -==: .::             :#+ ..            -%-              -%#-:            .=#-.               -#= ..          .   :+=.          .=*+:
         :=++:                                                  :=                :+.              .:...             ..                .-=                  .:.             .
    .      ..         .                                         ..          .     ..                                                    ..          .                 .
    .                 .                 .                 .                 .                 .                 .                 .                 .                 .
    The raster baseline cannot do the first task without retraining: in its order every top-half token comes
    before the bottom-half tokens it would have to read. The paper shows these tasks as pictures only (no metric).

[4] A ladder of depths with our shape rule w = 32 d, h = d (the paper's is w = 64 d), 600 steps each   [89s]
    d = 1: N = 18 d w^2 =   18,432   test CE: last map 1.127, all tokens 1.047
    d = 2: N = 18 d w^2 =  147,456   test CE: last map 1.046, all tokens 0.984
    d = 3: N = 18 d w^2 =  497,664   test CE: last map 1.010, all tokens 0.956
    fit L_last = (beta N)^alpha: alpha = -0.033, beta = 1.58e-06, Pearson r = -0.999   (paper: alpha = -0.23, r near -0.998)
    fit L_avg = (beta N)^alpha: alpha = -0.028, beta = 1.08e-05, Pearson r = -0.998   (paper: alpha = -0.2, r near -0.998)
    Our L is the raw test cross-entropy; the paper fits a reducible loss normalised by the irreducible loss over
    12 sizes from 18.5M to 2.0B parameters trained for 200 to 350 epochs. With the irreducible part left in, a
    much flatter slope is expected; the sign and the straight line in log-log are what carry over.

What matches the paper and what does not   [192s]
    Matches: the multi-scale residual tokenizer reconstructs exactly what its tokens encode (f_hat + residual = f),
    VAR generates a whole token map per call (4 calls against 85), the block-wise mask lets each map read only
    its prefix, in-painting, out-painting and editing need no new training, and test loss falls with N.
    Does not match, or is not tested: (a) on the same tokens the next-token baseline reaches a lower loss; the
    paper's AR baseline uses its own single-scale VQGAN and is compared by FID, which we cannot compute here.
    (b) The judge is a linear classifier on pixels, not FID or Inception score. (c) No classifier-free guidance
    (the paper samples with ratio 2.0), no perceptual or GAN loss, 4 scales instead of 10, V = 128 instead of 4096.
    (d) The scaling exponents come from 3 tiny models and raw losses, so they are not comparable to the paper's.

Total time 192s
```
