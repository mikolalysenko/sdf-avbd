vec3 contact(vec3 F, vec3 C, vec3 k, float mu) {
    F -= k * C;
    if (F.x <= 0.0) return vec3(0.0);
    float r = mu * F.x;
    float t2 = dot(F.yz, F.yz);
    if (t2 > r*r) F.yz *= r * inversesqrt(t2);
    return F;
}
