if __package__:
    from .video import main  # python -m ar_wordsearch
else:
    from video import main   # Run __main__.py directly in PyCharm


if __name__ == "__main__":
    main()
