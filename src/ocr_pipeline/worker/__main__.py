"""Run the worker: `python -m ocr_pipeline.worker`."""

if __name__ == "__main__":
    # Imported here because the render processes load this file too, and must
    # stay small.
    from ocr_pipeline.worker.app import main

    main()
