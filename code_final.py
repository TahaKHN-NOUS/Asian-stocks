"""Run the PRB222 study. The original team script is in originals/repository/."""
import sys
from asian_options.__main__ import main

if __name__ == '__main__':
    sys.argv.insert(1, 'study')
    main()
