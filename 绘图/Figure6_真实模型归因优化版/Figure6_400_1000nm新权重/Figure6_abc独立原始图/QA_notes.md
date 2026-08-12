# Independent Figure 6 panel QA

- Panels a, b and c were regenerated on separate Matplotlib canvases from the checkpoint-derived source arrays; they were not cropped from the combined figure.
- Panel a remaps image attribution to the original BMP geometry and preserves the complete leaf region and original aspect ratio.
- Panels a and b display the full configured 400-1000 nm axis with both endpoint ticks.
- Panel b uses the new 400-1000 nm model performance metrics.
- Panel c shows all 64 test-record stability values for each of five direct targets.
- No `bbox_inches="tight"` crop was used for the independent exports.
- PNG and TIFF exports are 600 dpi.
- SVG text remains editable and was not converted to font-glyph paths.
- Visual inspection found no clipped titles, panel labels, axes, tick labels or annotations.
- Panel a uses one square, leaf-centered display window for the RGB image and all three attribution overlays, preventing pale background pixels from shifting the leaf off-center.
- Panel a uses an enlarged 7.4 x 6.2 inch canvas with 14% bottom and 3.5% right safety margins; the CHL track, 400/1,000 nm ticks and x-axis title remain fully inside the canvas.
