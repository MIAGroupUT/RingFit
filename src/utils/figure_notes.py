"""Speaker notes for both generated decks and decks re-saved by PowerPoint."""
from pptx.enum.shapes import PP_PLACEHOLDER


def notes_body(slide):
    notes = slide.notes_slide
    if notes.notes_text_frame is None:
        # Some editors save an empty notes master. New slides then need their own body.
        shapes = notes.shapes
        used = {p.placeholder_format.idx for p in notes.placeholders}
        idx = next(i for i in range(3, len(used) + 4) if i not in used)
        shapes._spTree.add_placeholder(shapes._next_shape_id, "Speaker notes", PP_PLACEHOLDER.BODY,
                                      "horz", "quarter", idx)
    return notes.notes_text_frame
