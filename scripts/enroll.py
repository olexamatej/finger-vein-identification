"""Enrollment alias with ordinary argument forwarding."""
import sys
from infer import main

if __name__ == "__main__":
    main(["enroll", *sys.argv[1:]])
