0000000007810410 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_>:
 7810410:	test   %rdi,%rdi
 7810413:	je     781085a <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x44a>
 7810419:	push   %rbp
 781041a:	mov    %rsp,%rbp
 781041d:	push   %r15
 781041f:	push   %r14
 7810421:	push   %rbx
 7810422:	lea    -0x100(%rsi),%rax
 7810429:	shr    $0x2,%rax
 781042d:	and    $0xffffffffffffffc0,%rax
 7810431:	add    $0x40,%rax
 7810435:	vxorps %xmm0,%xmm0,%xmm0
 7810439:	mov    $0xffffffff,%r9d
 781043f:	jmp    78104ac <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x9c>
 7810441:	data16 data16 data16 data16 data16 cs nopw 0x0(%rax,%rax,1)
 7810450:	vxorps %xmm4,%xmm4,%xmm4
 7810454:	vaddps %zmm4,%zmm3,%zmm3
 781045a:	vsubps %zmm1,%zmm3,%zmm1
 7810460:	vaddps %zmm1,%zmm2,%zmm1
 7810466:	vaddps %zmm0,%zmm1,%zmm1
 781046c:	vextractf64x4 $0x1,%zmm1,%ymm2
 7810473:	vaddps %ymm2,%ymm1,%ymm1
 7810477:	vextractf128 $0x1,%ymm1,%xmm2
 781047d:	vaddps %xmm2,%xmm1,%xmm1
 7810481:	vshufpd $0x1,%xmm1,%xmm1,%xmm2
 7810486:	vaddps %xmm2,%xmm1,%xmm1
 781048a:	vmovshdup %xmm1,%xmm2
 781048e:	vaddss %xmm2,%xmm1,%xmm1
 7810492:	vaddss (%r8),%xmm1,%xmm1
 7810497:	vmovss %xmm1,(%r8)
 781049c:	add    $0x4,%r8
 78104a0:	add    %rdx,%rcx
 78104a3:	dec    %rdi
 78104a6:	je     7810854 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x444>
 78104ac:	cmp    $0x100,%rsi
 78104b3:	jae    78104e0 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0xd0>
 78104b5:	vxorps %xmm2,%xmm2,%xmm2
 78104b9:	vxorps %xmm3,%xmm3,%xmm3
 78104bd:	vxorps %xmm1,%xmm1,%xmm1
 78104c1:	xor    %ebx,%ebx
 78104c3:	mov    %rcx,%r10
 78104c6:	mov    %rsi,%r11
 78104c9:	cmp    $0x40,%r11
 78104cd:	jae    7810604 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x1f4>
 78104d3:	jmp    7810787 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x377>
 78104d8:	nopl   0x0(%rax,%rax,1)
 78104e0:	vxorps %xmm1,%xmm1,%xmm1
 78104e4:	mov    $0x40,%ebx
 78104e9:	mov    %rsi,%r11
 78104ec:	mov    %rcx,%r14
 78104ef:	vxorps %xmm3,%xmm3,%xmm3
 78104f3:	vxorps %xmm2,%xmm2,%xmm2
 78104f7:	jmp    781051f <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x10f>
 78104f9:	nopl   0x0(%rax)
 7810500:	add    $0xffffffffffffff00,%r11
 7810507:	add    $0x40,%rbx
 781050b:	lea    0x400(%r10),%r14
 7810512:	cmp    $0x100,%r11
 7810519:	jb     78105f0 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x1e0>
 781051f:	mov    %r14,%r10
 7810522:	vaddps (%r14),%zmm0,%zmm4
 7810528:	vaddps 0x40(%r14),%zmm4,%zmm4
 781052f:	vaddps 0x80(%r14),%zmm4,%zmm4
 7810536:	vaddps 0xc0(%r14),%zmm4,%zmm4
 781053d:	vaddps 0x100(%r14),%zmm0,%zmm5
 7810544:	vaddps 0x140(%r14),%zmm5,%zmm5
 781054b:	vaddps 0x180(%r14),%zmm5,%zmm5
 7810552:	vaddps 0x1c0(%r14),%zmm5,%zmm5
 7810559:	vaddps %zmm5,%zmm4,%zmm4
 781055f:	vaddps 0x200(%r14),%zmm0,%zmm5
 7810566:	vaddps 0x240(%r14),%zmm5,%zmm5
 781056d:	vaddps 0x280(%r14),%zmm5,%zmm5
 7810574:	vaddps 0x2c0(%r14),%zmm5,%zmm5
 781057b:	vaddps 0x300(%r14),%zmm0,%zmm6
 7810582:	vaddps 0x340(%r14),%zmm6,%zmm6
 7810589:	vaddps 0x380(%r14),%zmm6,%zmm6
 7810590:	vaddps 0x3c0(%r14),%zmm6,%zmm6
 7810597:	vaddps %zmm5,%zmm4,%zmm4
 781059d:	vaddps %zmm6,%zmm4,%zmm4
 78105a3:	vaddps %zmm4,%zmm3,%zmm3
 78105a9:	test   $0xc0,%bl
 78105ac:	jne    7810500 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0xf0>
 78105b2:	vsubps %zmm1,%zmm3,%zmm1
 78105b8:	vaddps %zmm1,%zmm2,%zmm4
 78105be:	vsubps %zmm2,%zmm4,%zmm2
 78105c4:	vsubps %zmm1,%zmm2,%zmm1
 78105ca:	vfpclassps $0x99,%zmm1,%k0
 78105d1:	knotw  %k0,%k1
 78105d5:	vmovaps %zmm1,%zmm1{%k1}{z}
 78105db:	vxorps %xmm3,%xmm3,%xmm3
 78105df:	vmovaps %zmm4,%zmm2
 78105e5:	jmp    7810500 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0xf0>
 78105ea:	nopw   0x0(%rax,%rax,1)
 78105f0:	add    $0x400,%r10
 78105f7:	mov    %rax,%rbx
 78105fa:	cmp    $0x40,%r11
 78105fe:	jb     7810787 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x377>
 7810604:	lea    -0x40(%r11),%r14
 7810608:	test   $0x40,%r14b
 781060c:	jne    7810680 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x270>
 781060e:	lea    0x100(%r10),%r15
 7810615:	add    $0x10,%rbx
 7810619:	vaddps (%r10),%zmm0,%zmm4
 781061f:	vaddps 0x40(%r10),%zmm4,%zmm4
 7810626:	vaddps 0x80(%r10),%zmm4,%zmm4
 781062d:	vaddps 0xc0(%r10),%zmm4,%zmm4
 7810634:	vaddps %zmm4,%zmm3,%zmm3
 781063a:	test   $0xf0,%bl
 781063d:	jne    7810672 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x262>
 781063f:	vsubps %zmm1,%zmm3,%zmm1
 7810645:	vaddps %zmm1,%zmm2,%zmm4
 781064b:	vsubps %zmm2,%zmm4,%zmm2
 7810651:	vsubps %zmm1,%zmm2,%zmm1
 7810657:	vfpclassps $0x99,%zmm1,%k0
 781065e:	knotw  %k0,%k1
 7810662:	vmovaps %zmm1,%zmm1{%k1}{z}
 7810668:	vxorps %xmm3,%xmm3,%xmm3
 781066c:	vmovaps %zmm4,%zmm2
 7810672:	mov    %r14,%r11
 7810675:	jmp    7810683 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x273>
 7810677:	nopw   0x0(%rax,%rax,1)
 7810680:	mov    %r10,%r15
 7810683:	mov    %r15,%r10
 7810686:	cmp    $0x40,%r14
 781068a:	jb     781078a <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x37a>
 7810690:	add    $0x20,%rbx
 7810694:	jmp    78106b9 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x2a9>
 7810696:	cs nopw 0x0(%rax,%rax,1)
 78106a0:	add    $0xffffffffffffff80,%r11
 78106a4:	add    $0x20,%rbx
 78106a8:	lea    0x200(%r10),%r15
 78106af:	cmp    $0x3f,%r11
 78106b3:	jbe    7810780 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x370>
 78106b9:	mov    %r15,%r10
 78106bc:	lea    -0x10(%rbx),%r14d
 78106c0:	vaddps (%r15),%zmm0,%zmm4
 78106c6:	vaddps 0x40(%r15),%zmm4,%zmm4
 78106cd:	vaddps 0x80(%r15),%zmm4,%zmm4
 78106d4:	vaddps 0xc0(%r15),%zmm4,%zmm4
 78106db:	vaddps %zmm4,%zmm3,%zmm3
 78106e1:	test   $0xf0,%r14b
 78106e5:	jne    781071a <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x30a>
 78106e7:	vsubps %zmm1,%zmm3,%zmm1
 78106ed:	vaddps %zmm1,%zmm2,%zmm4
 78106f3:	vsubps %zmm2,%zmm4,%zmm2
 78106f9:	vsubps %zmm1,%zmm2,%zmm1
 78106ff:	vfpclassps $0x99,%zmm1,%k0
 7810706:	knotw  %k0,%k1
 781070a:	vmovaps %zmm1,%zmm1{%k1}{z}
 7810710:	vxorps %xmm3,%xmm3,%xmm3
 7810714:	vmovaps %zmm4,%zmm2
 781071a:	vaddps 0x100(%r10),%zmm0,%zmm4
 7810721:	vaddps 0x140(%r10),%zmm4,%zmm4
 7810728:	vaddps 0x180(%r10),%zmm4,%zmm4
 781072f:	vaddps 0x1c0(%r10),%zmm4,%zmm4
 7810736:	vaddps %zmm4,%zmm3,%zmm3
 781073c:	test   $0xf0,%bl
 781073f:	jne    78106a0 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x290>
 7810745:	vsubps %zmm1,%zmm3,%zmm1
 781074b:	vaddps %zmm1,%zmm2,%zmm4
 7810751:	vsubps %zmm2,%zmm4,%zmm2
 7810757:	vsubps %zmm1,%zmm2,%zmm1
 781075d:	vfpclassps $0x99,%zmm1,%k0
 7810764:	knotw  %k0,%k1
 7810768:	vmovaps %zmm1,%zmm1{%k1}{z}
 781076e:	vxorps %xmm3,%xmm3,%xmm3
 7810772:	vmovaps %zmm4,%zmm2
 7810778:	jmp    78106a0 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x290>
 781077d:	nopl   (%rax)
 7810780:	add    $0x200,%r10
 7810787:	mov    %r11,%r14
 781078a:	test   %r14,%r14
 781078d:	je     7810450 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x40>
 7810793:	cmp    $0x1f,%r14
 7810797:	ja     78107c0 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x3b0>
 7810799:	cmp    $0xf,%r14
 781079d:	ja     78107f0 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x3e0>
 781079f:	shlx   %r14d,%r9d,%r11d
 78107a4:	not    %r11d
 78107a7:	kmovd  %r11d,%k1
 78107ac:	vmovups (%r10),%zmm4{%k1}{z}
 78107b2:	vxorps %xmm5,%xmm5,%xmm5
 78107b6:	jmp    781080e <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x3fe>
 78107b8:	nopl   0x0(%rax,%rax,1)
 78107c0:	vmovups (%r10),%zmm4
 78107c6:	vmovups 0x40(%r10),%zmm5
 78107cd:	cmp    $0x2f,%r14
 78107d1:	ja     7810818 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x408>
 78107d3:	sub    $0xffffffffffffff80,%r10
 78107d7:	shlx   %r14d,%r9d,%r11d
 78107dc:	not    %r11d
 78107df:	kmovd  %r11d,%k1
 78107e4:	vmovups (%r10),%zmm6{%k1}{z}
 78107ea:	vxorps %xmm7,%xmm7,%xmm7
 78107ee:	jmp    7810837 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x427>
 78107f0:	vmovups (%r10),%zmm4
 78107f6:	add    $0xf0,%r14b
 78107fa:	shlx   %r14d,%r9d,%r11d
 78107ff:	not    %r11d
 7810802:	kmovd  %r11d,%k1
 7810807:	vmovups 0x40(%r10),%zmm5{%k1}{z}
 781080e:	vxorps %xmm6,%xmm6,%xmm6
 7810812:	vxorps %xmm7,%xmm7,%xmm7
 7810816:	jmp    7810837 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x427>
 7810818:	vmovups 0x80(%r10),%zmm6
 781081f:	add    $0xd0,%r14b
 7810823:	shlx   %r14d,%r9d,%r11d
 7810828:	not    %r11d
 781082b:	kmovd  %r11d,%k1
 7810830:	vmovups 0xc0(%r10),%zmm7{%k1}{z}
 7810837:	vaddps %zmm0,%zmm4,%zmm4
 781083d:	vaddps %zmm5,%zmm4,%zmm4
 7810843:	vaddps %zmm6,%zmm4,%zmm4
 7810849:	vaddps %zmm7,%zmm4,%zmm4
 781084f:	jmp    7810454 <_ZN3ynn18sum_k1_fp32_avx512EmmmPKvPvS2_+0x44>
 7810854:	pop    %rbx
 7810855:	pop    %r14
 7810857:	pop    %r15
 7810859:	pop    %rbp
 781085a:	vzeroupper
 781085d:	ret
