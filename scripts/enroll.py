"""Enrollment entry point; shares the image/tensor/protocol CLI with infer.py."""
import sys
from infer import main

if __name__ == "__main__":
    sys.argv.insert(1, "enroll")
    main()
