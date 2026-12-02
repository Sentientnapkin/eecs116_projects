import sys; sys.argv=['x','raw','0','dbg']
exec(open('train.py').read().split("if __name__=='__main__':")[0])
import train as T
