"""Run the api: `python -m ocr_pipeline.api`."""

if __name__ == "__main__":
    # Imported here because the metrics process loads this file too, and must
    # stay small.
    from ocr_pipeline.api.server import main

    main()
