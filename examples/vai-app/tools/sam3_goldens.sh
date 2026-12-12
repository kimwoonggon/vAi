#!/bin/sh
# Written by   (contributor)
#
# demo-sam3's answers for JniSmokeTest.e_sam3AgainstTheDemo, on the same pixels the app sees:
# each sample JPEG decoded by ImageIO (as DesktopVisionIo does) and saved as PNG, then
# demo-sam3 --out on every (image, prompt) the test checks. stb_image (the demo's decoder)
# and ImageIO decode JPEG a level apart here and there, so the JPEGs themselves would not do.
#
#   sam3_goldens.sh DEMO_SAM3 [OUT]     DEMO_SAM3: a built demo-sam3 (models/experimental/sam3)
#                                       OUT: default <resultDir>/sam3/golden/png
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd)
DEMO=$1
OUT=${2:-${VAI_APP_RESULT_DIR:-$HERE/../../../result/vai-app}/sam3/golden/png}
IMAGES="$HERE/../../data/images"
JAVA_HOME=${JAVA_HOME:-/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home}
mkdir -p "$OUT"

jsh=$(mktemp -t sam3-goldens).jsh
cat > "$jsh" <<EOF
import javax.imageio.ImageIO;
import java.io.File;
for (String n : new String[]{"dog", "cam_high", "cam_left_wrist", "cam_right_wrist"}) {
  var img = ImageIO.read(new File("$IMAGES/" + n + ".jpg"));
  int w = img.getWidth(), h = img.getHeight();
  var out = new java.awt.image.BufferedImage(w, h, java.awt.image.BufferedImage.TYPE_INT_RGB);
  out.setRGB(0, 0, w, h, img.getRGB(0, 0, w, h, null, 0, w), 0, w);
  ImageIO.write(out, "png", new File("$OUT/" + n + ".png"));
}
/exit
EOF
"$JAVA_HOME/bin/jshell" -q "$jsh"
rm -f "$jsh"

for c in dog:dog dog:leash dog:blanket dog:shoe cam_high:shoe cam_left_wrist:shoe cam_right_wrist:shoe; do
    im=${c%%:*}
    p=${c##*:}
    "$DEMO" --image "$OUT/$im.png" --prompt "$p" --out "$OUT/demo-$im-$p.png" > "$OUT/demo-$im-$p.log" 2>&1
    echo "sam3_goldens.sh: $im \"$p\" -> $OUT/demo-$im-$p.json"
done
