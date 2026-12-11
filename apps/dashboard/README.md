# Stent Atlas

## Which results are loaded

The dashboard reads `runs.txt` for result folders. Use one absolute or project-relative path per line. The list includes the current all-scans baseline in `RESULTS/stents_automatic_ALL_baseline_oriented_m000` and the Vasculaid NL baseline in `RESULTS/vasculaid_nl_baseline_per_scan_m000`. Use the run selector under **Cases** when both runs have reviewable results. Uncomment a path under `BACKUP/results/` to review an archived run.

## Crown apex ground truth

Scans with hand-marked crown apices in `DATA/Ground_truths_EGJ/<scan>/Apexes selected by <observer>/*.mrk.json` carry a **GT** tag in the case list. The **GT** button limits the list to these scans. The server reads the observer folders and applies the step 01 z mirror to clicks from upside-down scans.

In the viewer, **Crown GT** (or the **G** key) shows or hides the points in every view. In image pairs the left image shows the clicked position in yellow and the right image colours it by the 3D distance to the nearest point of the mesh on screen (selected stage and template): green up to half the chosen limit, orange up to the limit, red beyond. The limit is set above the score blocks (0.5, 1 or 2 mm, or any value from 0.1 to 5 mm); the default is 1 mm, so green is up to 0.5 mm. It changes only the colours, counts and percentages, never the distances. It is a review setting, not a clinical standard, and `crown_gt_eval` (tables and figures) has its own fixed limits. This does not detect a mesh that slid along a wire. The score panel (one block per observer, all of that observer's points, not only those in view) shows the share of points within the chosen limit, the typical (median) distance, the largest distance, and how many points fall in each colour. Distances run from a clicked point to the nearest part of the mesh; lower is better. **Display → Print the distance** writes each point's distance in mm next to it. **Display** chooses the observer (default: observer2, who marked fewer points than observer1; with both, observer2 is a circle and observer1 a diamond), and how far from a CT plane a point may be and still be drawn (default 1.5 mm, so a drawn point can lie slightly off that slice). The unrolled view draws each point at the row whose cross-section passes through it, on its nearest branch. In **3D + CT**, set **3D view** to **Surface overlay** so the distance map colours do not compete with the point colours.

## Start the dashboard

```bash
cd CODE/apps/dashboard
conda activate SIRE
python server.py serve
```

Open [the local dashboard](http://127.0.0.1:9005) in a current browser. Keep the terminal open while reviewing scans and press **Ctrl+C** to stop the server. Use `--port` to choose another port. If you prefer to skip environment activation, use `python` in place of `python`.

Open **Cases** to choose a run, search the scan list, and select a template and stage. Click **Cases** again to give the images more room. The initial view prefers step 09 (local refinement) when present and otherwise uses step 06 (registered). The stage selector lets you inspect step 06 independently. Refresh runs to pick up new results. Only entries with a stage OBJ, oriented CT, extraction mask and image centerlines appear.

WebGL 2 displays the full 3D surfaces. When WebGL is unavailable, the viewer uses rotatable sampled points and keeps the axial CT and overlay controls available. The CT plane inside the 3D scene requires WebGL.

## Reviewing follow-ups

In **Cases**, the Vasculaid NL run groups repeat acquisitions by the patient ID before the scan date. For example, open a patient to compare its earliest and latest reviewable scans. Use the dated timeline, slider, or arrow buttons to move through visits. With **Side by side**, the reference can be any reviewable visit. **Link views** synchronizes the view, CT window and review position. Centerline and unrolled CT match the branch distance from each scan's own bifurcation. Axial, coronal, sagittal and the axial panel in **3D + CT** match the offset in millimetres from the aortic bifurcation in each scan, snapping to the nearest available slice. These positions provide an approximate anatomical match. Use **Single visit** for a larger view or **Show raw CT too** to show each scan's CT without the overlay alongside its overlay.

With two different reviewable visits open side by side, select **3D + CT → 3D view → Distance to paired visit** in either or both panes. A rigid fit between the two meshes removes their overall translation and rotation from the measurement. Each displayed vertex is colored by its distance to the closest vertex in the other mesh, with the same 0–6 mm scale in both directions. The legend names the comparison scan and flags different templates or stages. The map shows differences in the fitted shapes and can include differences in the automated fits.

**Download patient HTML** saves one offline report with the timeline, all available reviewable visits, their CT and fits, and the analysis. It reopens at your selected visits and view. **Comparison PNG** saves the two visible scans side by side in one image. The report lists acquisitions awaiting pipeline results. It saves one fitted model per visit, using the preferred template and stage when available and labeling the actual fit on each panel. Adjust the preferences before downloading to review a different set of fits. File size grows with the number and size of the scans.

### Follow-up analysis

**Follow-up analysis** plots change against elapsed days from the first reviewable scan and exports the measurements and source scan IDs to CSV. The analysis uses the same reference across visits. Changing the on-screen reference changes the side-by-side review.

- **Shape difference** pools symmetric nearest-vertex distances after whole-graft rigid alignment, with the median and 95th percentile reported in millimetres. Alignment uses up to 30 iterations of symmetric closest-point fitting with 4,096 deterministic area-weighted vertices from each mesh. It starts with the meshes centred in upright LPS and also tries a pose from matching vertex indices when triangle connectivity agrees. The better-overlapping pose seeds the fit. The final distances use the full target meshes. Whole-graft translation and rotation are removed. Residuals include both shape change and differences in how the models were fitted.
- **Renal offset** is the superior LPS coordinate of the top of the fitted mesh minus that of the automatically detected lowest renal origin from step 04. The change is the follow-up offset minus the reference offset. This one-axis measurement uses the fitted mesh top and the detected landmark in each visit. Inspect the fits and verify that the renals were identified consistently before interpreting an offset change as migration.
- Shape and offset changes are calculated only for visits with the same template and stage as the reference. Offset changes also require the lowest renal landmark to be on the same identified side in both scans. CSV rows retain visits with missing results or measurements.

## Reviewing a case

The dashboard opens in **Unroll CT** with **Registered mesh** selected. The default 3D distance map uses the selected run’s Step 05 extraction (`stent_mask/stent_struts.nii.gz`, label 1). Choose **Display → Overlay → Step 05 mask** or press **V** over the viewer to switch at the same branch, location and CT window. In each image pair, the left image shows the raw CT and the right adds the selected overlay.

- **Unroll CT** shows a 360° strip. With the pointer over the strip, the wheel (or ↑ ↓) moves it 1 mm per step and it stays centred on the current position, except at the ends of a branch; anywhere else the wheel scrolls the page (the same holds over the images of the other views). To go around the vessel, drag the strip sideways, scroll sideways, use Shift + wheel, or press ← →; the 360° picture wraps around (CT, overlay and GT points together; **Reset view** returns to 0°). The matching perpendicular section is in **Centerline CT**, which keeps the position. In every view the images are sized to the height left in the window (at least 150 px). Use **Span → Full branch** to see the whole branch, click a row, then switch back to **46 mm section** for detail at that level. In the full overview, horizontal angle and vertical arclength use independent scales. Choose **Main body**, **Left leg** or **Right leg**. Drag the slider or use the ±36 mm buttons for longer jumps. Click a row in the strip to centre it. Small ticks mark the row. **Wall sampling** adjusts the radial band (default ±4 mm) and its offset. The band follows the local Step 05 radius estimate with CT-based fallbacks. A radial maximum can combine features at different depths.
- **Centerline CT** shows a single plane perpendicular to the local vessel direction. Choose a 40, 60 or 90 mm field. The edge directions and full-scan axial slice identify the position. While following a branch, wheel down moves toward the feet and wheel up toward the head. **Go to marker** jumps to the supplied leg endpoint when available.
- **Axial, Coronal and Sagittal** use native CT planes and preserve the linked position. Scroll or use the arrow keys to step, or click a feature in a perpendicular section to locate it on the original axial CT. These views use physical pixel aspect ratios.
- **3D + CT** keeps the original rotation, surface layers and distance map. **Centerline CT** in its plane selector embeds the branch section in the WebGL scene; **Face section** turns the camera toward it. Choose **Axial** for the original native slice controls. With WebGL unavailable the canvas fallback displays rotatable points and the adjacent CT panel. The 3D distance map colors mesh vertices by distance to the nearest Step 05 strut voxel center (0, 1.5 and ≥3 mm). Different wires can be spatially close, and mask-only struts have no mesh vertex to color.
- **Export PNG** exports the active review with its overlays and location. **Download HTML** embeds the CT, geometry and sampling code for offline review.

The mesh overlay is computed from the actual selected Stage 07 or 09 triangles. In a CT plane it draws geometric intersections. In the unrolled strip it intersects each row’s physical plane, clips the resulting segments to the selected radial band and projects them around the circumference. Step 05 samples native label membership in the corresponding plane or band. Changing overlay leaves CT sampling fixed. The CT sampling and transported centerline frames come from `wall-sampling.js` and `analysis.js` in this folder, copies of the strut annotator's files taken on 2026-11-25. The dashboard code does not use anything in `gt_annotation_app`; a fix made there has to be copied over by hand.

## Batch previews

From the same folder and SIRE environment, export one run using its exact directory name:

```bash
python server.py export --run stents_automatic_ALL_baseline_oriented_m000
```

Add `--scan <scan-folder>` to export a single scan. For repeated acquisitions, batch export writes one report per patient under `previews/<run>/patients/<patient>/`. Add `--patient <patient-id>` to export one report. Run `python server.py export` to export every available run.

Open the patient reports under `patients/` for the timeline and side-by-side views. Their scan data is embedded directly in the report. The dashboard and single-scan exports cache individual previews under `previews/<run>/<scan>/<template>/<stage>.html`.

A repeat export skips current previews. Changes to the input sizes or modification times, exporter, viewer markup or browser bundle trigger a rebuild. Use `--out` to choose a different preview directory on the same filesystem as `~/tmp`. Batch export continues past failed cases and reports a nonzero status if any failed. Dashboard and batch export only read existing pipeline results.

## Geometry

The exporter reads the stage mesh in pipeline physical LPS millimetres and converts it and the image centerlines into the oriented CT grid's physical axes using its origin and direction. The mask must share the CT grid. The display crop covers the mesh, extraction and centerlines with a 12 mm margin inside the CT field of view. Mask surfaces use the half-voxel isosurface of each binary label. The 3D template retains its triangles. CT pixels in the export use signed 16-bit rounded HU. Preview generation uses CPU and existing outputs, with no registration or segmentation rerun.

The browser source is in `viewer.js` and its ready-to-run bundle in `viewer.bundle.js`. The bundle includes Three.js 0.170.0 and OrbitControls (see THREE-LICENSE.txt). To rebuild after frontend changes, bundle viewer.js with esbuild and that version of three on the module search path.

From the dashboard folder, run `node tests/mesh-sections.mjs` to check triangle-plane intersections, radial-band clipping and the 360° seam.

Run `node tests/mesh-comparison.cjs` to check rigid alignment, deformation detection and the nearest-vertex search used by the visit maps.

With Playwright and Chromium available, `node tests/review.cjs /path/to/exported/local.html` checks the offline viewer and compares a rendered axial slice against the exported native CT and Step 05 voxels. Set `PLAYWRIGHT_MODULE` and `CHROMIUM_PATH` to use existing local installations.

Run `node tests/follow-up.cjs /path/to/patient/report.html` to check offline timeline navigation, linked views, PNG snapshots and CSV export on a report with two or more reviewable visits.
