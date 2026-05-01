import sys
from parsers.nal_scanner import NALScanner

def check_nal_types(filename):
    with open(filename, 'rb') as f:
        data = f.read()
    scanner = NALScanner(data)
    nal_units = scanner.scan()
    types = set(unit['nal_type'] for unit in nal_units)
    print("Found NAL types:", sorted(types))
    if 7 in types:
        print("✅ SPS found")
    if 8 in types:
        print("✅ PPS found")
    if 5 in types:
        print("✅ IDR found")

if __name__ == "__main__":
    check_nal_types(sys.argv[1])
