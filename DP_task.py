import numbers
from collections import deque
from time import perf_counter


class Point:
    def __init__(self, x, y):
        self.x = (x)
        self.y = (y)
        
    def norm_squared(self):
        return self.x**2 + self.y**2
        
    def __eq__(self, other):
        if isinstance(other, Point):
            if self.x == other.x and self.y == other.y:
                return True
            return False
        elif other is None:
            return False
        else:
            raise ValueError
        
    def __add__(self, other):
        if isinstance(other, Point):
            return Point(self.x + other.x, self.y + other.y)
        elif isinstance(other, numbers.Number):
            return Point(self.x + other, self.y)
        else:
            raise ValueError

    def __sub__(self, other):
        if isinstance(other, Point):
            return Point(self.x - other.x, self.y - other.y)
        elif isinstance(other, numbers.Number):
            return Point(self.x - other, self.y)
        else:
            raise ValueError

    def __mul__(self, scalar):
        return Point(self.x * scalar, self.y * scalar)

    def __repr__(self):
        return f"Point({self.x}, {self.y})"
    
    def round(self):
        return Point(round(self.x), round(self.y))

def cross(a: Point, b: Point):
    '''
    Cross product
    '''
    return a.x * b.y - a.y * b.x

def segment_intersection(p1, p2, p3, p4, eps=1e-6):
    """
    Returns Point of intersection between segments p1-p2 and p3-p4.
    Rounds to the integer coordinates.
    """

    r = p2 - p1
    s = p4 - p3

    denom = cross(r, s)

    if denom == 0:
        return None
        raise ValueError("Segments are parallel or collinear")

    t = cross(p3 - p1, s) / denom
    u = cross(p3 - p1, r) / denom

    if 0 <= t <= 1 and 0 <= u <= 1:
        # round to integer
        return (p1 + r * t).round()

    return None
    raise ValueError("Segments do not intersect")


def smooth(curve, eps=1e-6):
    if len(curve) < 3:
        return curve
    
    curve_new = [curve[0]]
    for i in range(1, len(curve)-1):
        if cross(curve[i] - curve_new[-1], curve[i+1] - curve_new[-1]) != 0:
            curve_new.append(curve[i])
    curve_new.append(curve[-1])
    
    return curve_new


def binsearchL(curve, x):
    l = -1
    r = len(curve)
    while l < r - 1:
        m = (l + r) // 2
        if curve[m].x < x:
            l = m
        else:
            r = m
    return r

def binsearchR(curve, x):
    l = -1
    r = len(curve)
    while l < r - 1:
        m = (l + r) // 2
        if curve[m].x <= x:
            l = m
        else:
            r = m
    return l


def sliding_window_max(curve, q, max_x=100_000, eps=1e-12, verb=False):
    '''
    Sliding window max of width q. 
    Returns curve that follows the right end or the window.
    Expands domain to the right, truncates to the max_x. 
    
    We move the window to the right watching intersections and other nodes.
    We keep track of highest points that are below our window using deque of points that increase by x and decrease by y.
    There are 3 possibilities: the window slides up, down or horizontally.
    '''
    
    dq = deque() # indices, the max element is on the left, decreasing
    curve_new = [curve[0]]
    
    wL = curve[0]-q # window left end position
    wR = curve[0] # window right end position
    iL = 0 # indices of the plot corresponding to window left
    iR = 0 # indices of the plot corresponding to window right
    
    dq.append(wR)
    curve.append(curve[-1]+q)
    
    # break if got to max
    while wR.x < curve[-1].x:
        if verb:
            print('window L M R:', wL, dq[0], wR)
            print('dq:', dq)
        assert wR.x - wL.x == q
        assert wL.y == dq[0].y == wR.y
        dq_addleft = None
        if dq[0] == wR and wR.y <= curve[iR+1].y: # slide up or horizontal
            if verb:
                print('slide up or horizontal')
            curve_new.append(curve[iR+1])
            dq_add = [curve[iR+1]]
        elif dq[0] == wL: # slide down
            if verb:
                print('slide down')
            pN = segment_intersection(curve[iL]+q, curve[iL+1]+q, curve[iR+1], Point(curve[iR+1].x, wR.y)) # next grid node first
            pM = None
            if len(dq) > 1:
                M = dq[1] # next biggest y
                pM = segment_intersection(curve[iL]+q, curve[iL+1]+q, M, M+q) # next biggest y first
            pI = segment_intersection(curve[iL]+q, curve[iL+1]+q, curve[iR], curve[iR+1]) # intersects plot first
            p = None
            x_min = max_x+q
            for p_ in [pI, pM, pN]:
                if not p_ is None:
                    if p_.x <= x_min:
                        p = p_
                        x_min = p.x
            curve_new.append(p)
            if verb:
                print("point intersection:", pI)
                print("point biggest y:", pM)
                print("point nearset node:", pN)
            if p == pI:
                dq_add = [p]
            elif p == pN:
                dq_addleft = p-q
                dq_add = [curve[iR+1]]
            elif p == pM:
                # dq_addleft = p-q
                dq_add = []
            else:
                raise ValueError
        else: # slide horizontally
            if verb:
                print('slide horizontally')
            deltaL = (dq[0] - wL).x
            deltaR = (curve[iR+1] - wR).x
            deltaI = None
            if not wR == curve[iR]:
                pI = segment_intersection(wR, wR+q, curve[iR], curve[iR+1])
                if not pI is None:
                    deltaI = (pI - wR).x
            if verb:
                print('dq[0] == wR', dq[0] == wR)
                print("delta intersection:", deltaI)
                print("delta biggest y:", deltaL)
                print("delta nearset node:", deltaR)
            delta = min((deltaL, deltaR))
            if not deltaI is None:
                # workaround
                if deltaI > 0:
                    delta = min((delta, deltaI))
            curve_new.append(wR+delta)
            # workaround
            if (not deltaI is None) and (delta == deltaI):
                dq_add = [curve_new[-1]]
            elif delta == deltaR:
                dq_add = [curve[iR+1]]
            elif delta == deltaL:
                dq_add = []
            else:
                ValueError
        # assert that window moved
        assert curve_new[-1].x > wR.x
        # move window
        wR = curve_new[-1]
        wL = wR-q
        iL = binsearchR(curve, wL.x)
        iR = binsearchR(curve, wR.x)
        # update deque
        for p in dq_add:
            while dq and dq[-1].y <= p.y:
                dq.pop()
            dq.append(p)
        while dq[0].x < wR.x - q:
            dq.popleft()
        if not dq_addleft is None:
            if dq_addleft.y > dq[0].y:
                dq.appendleft(dq_addleft)
        
        if verb:
            print("curve:", curve_new)
            print()
        
    # truncate to domain
    if curve_new[-1].x > max_x:
        iF = binsearchR(curve_new, max_x)
        p = segment_intersection(curve_new[iF], curve_new[iF+1], Point(max_x, curve_new[iF].y), Point(max_x, curve_new[iF+1].y))
        if p is None:
            p = segment_intersection(curve_new[iF], curve_new[iF+1], Point(max_x, curve_new[iF].y-1), Point(max_x, curve_new[iF].y+1))
        curve_new = curve_new[:iF]
        curve_new.append(p)
        
    return curve_new


def solve(path_csv='./data_v2.csv', verb=False):
    with open(path_csv, 'r') as data:
        max_x = 100_000
        dp = [Point(0, 0)]
        data.readline()
        for line in data:
            time_id, price, qty = line.split(',')
            time_id, price, qty = int(time_id), int(100*float(price)), int(qty) # multiply price by 100 so it's integer
            if verb:
                print(time_id, price, qty)
            # if qty < 0 we get money, if qty > 0 we spend money
            if qty < 0:
                g = [Point(p.x, p.y - price * p.x) for p in dp]
                g = sliding_window_max(g, -qty, max_x)
                g = smooth(g)
                dp = [Point(p.x, p.y + price * p.x) for p in g]
            # Reflect the array to track the left end of the window (workaround)
            else:
                g = [Point(p.x, p.y - price * p.x) for p in dp]
                g = [Point(-p.x, p.y) for p in g[::-1]]
                g = sliding_window_max(g, qty, max_x)
                g = smooth(g)
                g = [Point(-p.x, p.y) for p in g[::-1]]
                dp = [Point(p.x, p.y + price * p.x) for p in g]
        iL = binsearchL(dp, 0)
        iR = binsearchR(dp, 0)
        if iL == iR:
            return dp[iL].y / 100
        else:
            return segment_intersection(dp[iL], dp[iR], Point(0, min((dp[iL].y, dp[iR].y))), Point(0, max((dp[iL].y, dp[iR].y)))).y / 100
            

if __name__ == "__main__":
    t1 = perf_counter()
    print(f"Answer: {solve(path_csv='./data_v2.csv')}")
    t2 = perf_counter()
    print(f"Time est: {t2 - t1} s")