//
// HRTK: MaskedUpscale.compute
//
// Copyright (c) 2023 Brandon Matthews
//

Shader "VSTAR/InpaintUpscale"
{
    Properties
    {
        // Source texture
        [HideInInspector] _MainTex ("Texture", 2D) = "white" {}
        // Fill texture
        [HideInInspector] _FillTex ("Texture", 2D) = "white" {}
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" }
        LOD 100

        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag

            float EPSILON = 1e-6f;

            #include "UnityCG.cginc"

            sampler2D _MainTex;
            float4 _MainTex_ST;
            float4 _MainTex_TexelSize;

            sampler2D _FillTex;

            float4 blerp (float4 c00, float4 c10, float4 c01, float4 c11, float tx, float ty) {
                return lerp(lerp(c00, c10, tx), lerp(c01, c11, tx), ty);
            }
            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 destUV : TEXCOORD0;
            };			

            v2f vert ( appdata_img v )
            {
                v2f o;
                
                o.pos = UnityObjectToClipPos(v.vertex);
                o.destUV = v.texcoord;
                return o; 
            }					
		
            fixed4 frag ( v2f i ) : SV_Target
            {   
                fixed4 fillPixel = tex2D(_FillTex, i.destUV);

                // Check if this is a masked pixel (red channel < 0.001 means masked area)
                if (fillPixel.r < 0.001) {
                    // Mask pixel - 需要从srcMap中采样填充值
                    // srcMap是下采样的版本，所以UV坐标需要缩放
                    float2 srcUV = i.destUV * 0.5;  // 缩放到源纹理坐标

                    // 获取4个相邻像素用于双线性插值
                    float2 uv00 = srcUV;
                    float2 uv10 = srcUV + _MainTex_TexelSize.xy * half2(1, 0);
                    float2 uv01 = srcUV + _MainTex_TexelSize.xy * half2(0, 1);
                    float2 uv11 = srcUV + _MainTex_TexelSize.xy * half2(1, 1);

                    // 采样颜色
                    float4 c00 = tex2D(_MainTex, uv00);
                    float4 c10 = tex2D(_MainTex, uv10);
                    float4 c01 = tex2D(_MainTex, uv01);
                    float4 c11 = tex2D(_MainTex, uv11);

                    // 计算插值权重（基于小数部分）
                    float2 fracCoord = frac(srcUV * _MainTex_TexelSize.zw);
                    
                    // 双线性插值
                    fillPixel = blerp(c00, c10, c01, c11, fracCoord.x, fracCoord.y);
                }

                return fillPixel;
            }

            ENDCG
        }
    }
}
