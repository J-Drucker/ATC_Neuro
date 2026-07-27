def test_public_api():
    import harmonize

    assert callable(harmonize.load_ufa)
    assert harmonize.__version__ == "0.1.0"
