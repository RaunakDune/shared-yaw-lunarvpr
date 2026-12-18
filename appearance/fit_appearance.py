from trial import *
if __name__=='__main__':
    assert not lock.exists()
    for split in [0,1,2]:
        for m in (0,2,4,6):cache(m,split,True)
    calibrate(False)
    calibrate(True)
