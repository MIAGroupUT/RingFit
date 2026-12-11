# Point Annotator

Annotate stent-graft landmarks on the 65 oriented CT scans. The editor has a case queue, linked axial/coronal/sagittal views and 3D controls. It loads CT and centreline geometry. The annotation layer consists of the current observer’s points.

## Start the app

Run this on the scan machine using the existing SIRE environment.

```bash
python -B CODE/apps/gt_point_annotation/server.py
```

Open [Point Annotator](http://127.0.0.1:8771). For Remote SSH, forward port **8771** in the VS Code Ports panel or run `ssh -N -L 8771:127.0.0.1:8771 YOUR_SSH_HOST` on your workstation. The server binds to loopback. Use `--port` to choose a different port and `--observer NAME` to collect points under a named observer.

## Place and review landmarks

1. Each scan opens in **Unrolled CT**. Choose **Crown**, **Apices**, or a numbered main-body or limb ring under **Landmark group**. Use **Apices** for a combined point list like the existing Gore RLT annotations.
2. Scroll or drag in any direction to pan. Horizontal motion wraps around the stent, while vertical motion moves along the branch. Shift-scroll pans horizontally with a mouse wheel. Use **Ctrl/Cmd-scroll** or **−** and **+** to zoom. **Fit** resets the zoom and horizontal position. Use the **Section** slider to jump along the branch or choose **Full branch** to fit its entire length.
3. With **Add points** active, click an apex to place a point at the native voxel of the displayed radial peak. **Linked CT** opens the corresponding slices for checking depth. In the linked planes, scroll through slices, Ctrl/Cmd-wheel to zoom, or Alt-drag to pan. **Go proximal** centres the view near the proximal graft region. The **Case** tab also jumps to the bifurcation and limbs.
4. Scroll over 3D to move through linked axial slices, including when the 3D pane is expanded. Ctrl/Cmd-scroll zooms and dragging rotates the view. For points only, turn off **Layers → Axial CT in 3D**. Select a point in **Points** or the 3D view to jump to it. **Move selected** takes the next click as its new location. Use **Delete selected**, **Undo**, or **Redo** to revise the list.
5. **Save GT** writes points from all edited groups. **Mark done** saves and marks this observer’s case complete. **Next unfinished** follows the current case filters.

## Files

By default each saved group is a separate Slicer Fiducial file under:

```text
DATA/Ground_truths_EGJ/<scan>/Apexes selected by Point Annotator/crown.mrk.json
DATA/Ground_truths_EGJ/<scan>/Apexes selected by Point Annotator/apices.mrk.json
DATA/Ground_truths_EGJ/<scan>/Apexes selected by Point Annotator/ring_01.mrk.json
DATA/Ground_truths_EGJ/<scan>/Apexes selected by Point Annotator/left_ring_01.mrk.json
```

With `--observer NAME`, the folder ends in `Point Annotator (NAME)`. Positions are continuous original-scan **LPS millimetres**, including for scans mirrored by step 01. Open a markup with the corresponding original scan in Slicer. The registration dashboard discovers these observer folders using its existing **GT** controls. Reload the dashboard to pick up new files.

Use `--gt-root ~/tmp/MY_OUTPUT_FOLDER` for a separate annotation run. The GT root and `~/tmp` must share a filesystem for atomic file replacement.
